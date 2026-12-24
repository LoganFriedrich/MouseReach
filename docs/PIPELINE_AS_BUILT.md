# How the MouseReach pipeline actually works

Describes: src/mousereach/watcher, src/mousereach/archive, src/mousereach/config.py, src/mousereach/pipeline/
The companion document is `PIPELINE_PROCESS_AS_DESCRIBED.md`, which records
how the pipeline is *supposed* to work.

This file describes how the pipeline works today, read from the code. If you change the pipeline,
change this file in the same commit.

The file:line references below were taken from an older
version of the code and many no longer match; find the code by the function,
class or constant named beside each reference.

---

## 1. Where videos come in, and what is watching

HOW VIDEOS ENTER THE SYSTEM, AND HOW MANY WATCHERS THERE ARE - as the code actually works today.

1. THE FRONT DOOR

There is exactly one folder the system watches for new eight-mouse collage videos. The code builds it as NAS_ROOT / "Unanalyzed" / "Multi-Animal" (src/mousereach/config.py:109). NAS_ROOT is not hard-coded; it comes from the `nas_root` key in each machine's ~/.mousereach/config.json (src/mousereach/config.py:96). On every machine in the shipped machine profiles that key is <nas_root>, so the real front door today is:

    <nas_root>\Unanalyzed\Multi-Animal

Three things about this folder are easy to get wrong:

  - The scan is one level deep. The code lists that folder's direct contents with iterdir() (src/mousereach/watcher/state.py:70). A video placed in Unanalyzed itself, or in any other subfolder of Unanalyzed, is never seen.
  - Only five file extensions count: .mkv, .avi, .mp4, .mov, .wmv (src/mousereach/watcher/state.py:27 and :75).
  - The filename is a hard gate. It must read YYYYMMDD_{eight comma-separated animal IDs}_{tray letter}{run number}.ext - for example 20250101_CNT0101,CNT0102,...,CNT0108_P1.mkv. The date must be a real date and not in the future, and the tray letter must be P, E or F (src/mousereach/watcher/validator.py:106 and :111-118). A file that fails any of these is moved to a quarantine folder and never processed (src/mousereach/watcher/state.py:112). The quarantine folder defaults to NAS_ROOT\Processing\Quarantine (src/mousereach/config.py:720-726).

What software records the videos is outside the code. Recording and naming are human steps. Copying the file into Unanalyzed\Multi-Animal is a human step too, unless the recording PC's watcher has watcher.recording_outbox set: then that watcher sends named recordings there itself, outside recording time (docs/SENDING_RECORDINGS.md). The recording-related settings (section 4 lists them) are: watcher.pause_while_running (a GPU node pauses itself while the named recording program is open; see "the watcher pauses itself while a recording program runs" at the end), watcher.recording_days / recording_hours, watcher.pause_during_recording_hours, and the recording check (watcher.recording_min_minutes / recording_min_frames / recording_min_kb_per_second).

There is one other, deliberate way in: a one-off command copies archived ASPA collages into that same folder, re-encoding their names into the required format first (src/mousereach/aspa/import_collages.py:84, :229). It is run by hand, not on a timer.

Once a collage has been cropped it is left in place; much later, a separate slow-cadence job on the processing node moves a collage out to Analyzed\Multi-Animal, but only once every single-mouse video cut from it has finished the whole pipeline cleanly (src/mousereach/watcher/orchestrator.py:1404-1420).

2. HOW MANY WATCHERS - THE HONEST COUNT

There is ONE pipeline watcher PROGRAM with TWO ROLES, plus TWO other unrelated watcher daemons.

The pipeline watcher is started by the command `mousereach-watch` (pyproject.toml:178). On startup it reads the `watcher.mode` setting from ~/.mousereach/config.json and picks one of two behaviours (src/mousereach/watcher/cli.py:292-302):

  - mode = "processing_server"  -> ProcessingOrchestrator (src/mousereach/watcher/orchestrator.py:1315)
  - anything else, including a missing value, which defaults to "dlc_pc" (src/mousereach/config.py:676) -> DLCOrchestrator (src/mousereach/watcher/orchestrator.py:356)

The two roles watch DIFFERENT folders, which is the cleanest way to tell them apart:

  - The graphics-card role watches the collage front door, Unanalyzed\Multi-Animal, plus Unanalyzed\Single_Animal (src/mousereach/watcher/watcher.py:62-70). It crops collages, runs DeepLabCut, and hands the results off.
  - The processing-server role never looks at the front door at all. It watches only NAS_ROOT\Processing\Posed, the folder where posed videos are staged (src/mousereach/config.py:128, src/mousereach/watcher/orchestrator.py:1364-1371). It never crops a collage and never runs DeepLabCut - its work queue only contains archive, failed-video retry, intake, pipeline and reprocess items (src/mousereach/watcher/orchestrator.py:1432-1531).

The clean two-role split has an important exception. A second setting, `watcher.also_process` (src/mousereach/config.py:678), when true, makes the graphics-card role skip the handoff entirely: it runs the analysis algorithms locally and archives the finished results itself (src/mousereach/watcher/orchestrator.py:513, :528, :548). On a graphics-card machine with also_process set to true, ONE watcher does the entire job end to end and the processing node never sees those videos.

Two further watcher daemons ship in the same package and are genuinely separate programs:

  - `mousereach-backup` (pyproject.toml:197) runs a timed copy of the configured folders to a backup location using robocopy (src/mousereach/watcher/backup.py, `BackupWatcher`). It only starts if a `backup` section is enabled in the config file (src/mousereach/watcher/backup.py, `main`).
  - `mousereach-sync-watch` (pyproject.toml:174) watches the Processing folder and pushes new results into the central database (src/mousereach/sync/watcher.py:121). The pipeline watcher writes no results into any results database; it writes only its own shared record (watcher_central.db). A results database pulls the features files from Analyzed itself, or mousereach-sync-watch pushes them where central_db is configured.

A class called FileWatcher also exists (src/mousereach/watcher/watcher.py:32) but it is a helper used inside both orchestrators, not something anyone launches.

3. WHO RUNS THE GRAPHICS-CARD ROLE, AND HOW IT IS ENFORCED

The role is declared by a human in the config file, not detected from the hardware. But once declared, the command-line entry point checks the hardware before it will start. For any mode other than "processing_server" it requires: the network drive to exist, the DeepLabCut configuration file to exist, ffmpeg on the command path, and a usable graphics card (src/mousereach/watcher/cli.py:238-266). "Usable" means TensorFlow or PyTorch can see a card (src/mousereach/gpu.py:72); the PyTorch check is explicitly CUDA and returns false for a CPU-only build (src/mousereach/gpu.py:152), and the TensorFlow check on Windows is CUDA-backed too, with the code warning that TensorFlow past 2.10 has no native Windows card support (src/mousereach/gpu.py:122-130). With no card, the watcher prints the problem and exits (src/mousereach/watcher/cli.py:263, :274-276). The card number to use comes from `watcher.dlc_gpu_device`, default 0 (src/mousereach/config.py:658), and is passed straight to DeepLabCut as its `gputouse` argument (src/mousereach/watcher/orchestrator.py:930, src/mousereach/dlc/core/batch.py:272).

Two gaps in that enforcement are worth knowing:

  - The napari control panel starts the same DLCOrchestrator with no hardware check (src/mousereach/watcher/control_widget.py, `WatcherControlWidget._start`). Its 'Run as' must equal watcher.mode or the start is refused, it takes the same one-watcher-per-machine lock as mousereach-watch (watcher/singleton.py), and it refuses to start while a watcher_stop.flag is left behind.
  - Even on the command line, if the card check itself throws an error, the failure is downgraded to a log warning and startup continues (src/mousereach/watcher/cli.py:267-269).

The processing-server role has no graphics-card requirement, which is consistent with its own code: when it finds a video that needs DeepLabCut re-run, it explicitly hands it back rather than doing it, with the comment "can't do it here (no CUDA)" (src/mousereach/watcher/orchestrator.py:1494-1497).

4. THE SETTINGS THAT DECIDE ALL OF THIS

All of these live in ~/.mousereach/config.json on each machine, and setup defaults for a lab's machines come from the lab's own profiles file (found via MOUSEREACH_LAB_PROFILES, then ~/.mousereach/lab_profiles.json, then src/mousereach/setup/lab_profiles.json; the shipped .example is only a template), matched by hostname and by which drive letters are present.

  - nas_root - the shared pipeline root. Everything above (the front door, the staging folder, the review queues, the final Analyzed folder) hangs off it. If it is unset, every one of those paths is unset too and each tool says "nas_root is not configured" and names mousereach-setup.
  - processing_root - the local fast drive where work actually happens.
  - watcher.mode - "dlc_pc" (the default when absent) or "processing_server". Chooses which of the two roles the one watcher program plays.
  - watcher.also_process - true means a graphics-card machine runs the whole pipeline itself instead of handing off; false means it stops after DeepLabCut and stages the result for the server.
  - watcher.dlc_gpu_device - which graphics card number DeepLabCut uses, default 0.
  - watcher.pause_while_running - programs that pause this watcher while they run (process names such as recorder.exe). Empty by default, which means the watcher never checks for any program. A running watcher follows edits to it without a restart.
  - watcher.pause_resume_grace_seconds - how long every listed program must have been closed before work starts again, default 120.
  - watcher.recording_days / watcher.recording_hours - optional, e.g. "Mon-Fri" and "08:00-18:00" on the machine's clock: when recording can happen at all. Outside them an open listed program does not pause the watcher. Empty = any day / any hour.
  - watcher.pause_during_recording_hours - optional, true/false (default false). True = the recording days/hours ARE the rule: no work at all inside them, whether or not a recording program is open, and full work outside them whatever is open (a pose running when the window starts is stopped). Set it on a machine that films in fixed hours, where a recording program left open after filming would otherwise keep the node idle. Edit ~/.mousereach/config.json; a running watcher follows the change without a restart. It needs recording_days and/or recording_hours. With it true and neither set, the watcher never pauses for recording at all -- the program list is not consulted either (deliberate: no window). While it pauses, the reason shown is 'recording hours (<days>, <hours>): no work until they end'.
  - backup.enabled - whether the separate backup daemon will start.

Other watcher settings (all under "watcher" in the same file; the default applies when the key is absent):

  - watcher.poll_interval_seconds - how often the watcher looks for work, default 30.
  - watcher.stability_wait_seconds - how long a new file's size must stay unchanged before it is used, default 60.
  - watcher.max_retries - how many times a failed video is tried again, default 3.
  - watcher.max_local_pending - (processing server) how many newly posed videos intake may hold in its local Processing folder, waiting for the pipeline, before it takes in no more, default 2. Videos that came in another way (taken back from a review queue, ordered re-run from a step, a filed video's re-run) and videos held for their hand scores or a refused route are not counted (`_counts_against_intake`; section "the intake limit counts only intake").
  - watcher.idle_pipeline_batch - (a single machine's automatic watcher) how many new pipeline items it takes while there is nothing to pose, before it looks for pose work again, default 4.
  - watcher.drain_seconds - (processing server, and the processing half of a single machine) how long, after one scan, the watcher goes on working through the items that are ready before it scans again, default 300, at most 900 (more, or infinity, counts as 900, with one warning in the log). 0, a negative number or text = one item per scan, as the loop used to run. true/false is refused: the default is used, with a warning. A graphics-card PC ignores it (section "the processing watcher works through ready items between scans"). A running watcher reads it at its start, so a change needs the stop-flag restart.
  - watcher.pipeline_lanes - (processing server, and the processing half of a single machine) how many videos a drain runs at once through the pipeline steps and filing, each in a worker process of its own. "auto" (the value when absent): the watcher raises and lowers the number itself as the load allows (section "automatic lanes"). A number is fixed: 1 = one at a time, at most 16 (more counts as 16, with a warning). Text other than "auto", a fraction or true/false is refused: 1, with a warning. Intake, re-runs of filed videos, the scan and the review return stay one at a time in the watcher itself. A graphics-card PC ignores it. A running watcher reads it at its start, so a change needs the stop-flag restart (section "pipeline lanes").
  - watcher.resource_share - how much of this computer MouseReach may use, a whole percent 10 to 100 (default 75): the ceiling of automatic lanes.
  - watcher.review_return_sweep_seconds - (processing server, and the processing half of a single machine) the longest the review return goes without looking at any one bundle of the review queues in full, default 3600 (an hour), at most 86400 (more, or infinity, counts as 86400, with one warning). Between two such looks a bundle is looked at on the first scan after anything the return can see about it changes. 0 or a negative number = every bundle on every return scan, exactly as the return ran before this setting existed. Text, NaN or true/false is refused: the default, with a warning. A graphics-card PC ignores it. A running watcher reads it at its start, so a change needs the stop-flag restart (section "the scan steps look at what changed").
  - watcher.repose_batch - how many re-pose requests a GPU node holds at once, default 2.
  - watcher.dlc_config_path - the DeepLabCut project's config.yaml. Unset = nothing is posed (section 3, step 5).
  - watcher.dlc_shuffle - which trained network of that project is used. Unset = taken from dlc_scorer in pipeline_versions.json.
  - watcher.db_path - where the watcher's own database is kept. Unset = <processing_root>/watcher.db on a GPU PC only; a processing server must name it, and every command refuses otherwise (docs/WATCHER_DB_DICTIONARY.md, section 1).
  - watcher.quarantine_dir - where misnamed files are moved. Unset = <nas_root>\Processing\Quarantine.
  - watcher.work_priority - which work is taken first (docs/WORK_PRIORITY.md). Unset = the default order.
  - watcher.notify_safe_to_record - default true: show on this machine's screen when its work has stopped for a recording program. Only used when pause_while_running lists programs.
  - watcher.recording_outbox - unset by default. Set on a recording PC to the folder where people save and rename recordings: the watcher then sends every correctly named recording to Unanalyzed\Multi-Animal outside recording time (docs/SENDING_RECORDINGS.md). Its companions: recording_outbox_stable_minutes (default 5, how long a file must stay unchanged), recording_outbox_warn_after_failures (default 3 failed copies in a row before the file is shown in red), recording_outbox_cycle_seconds (default 120, how long the running watcher may spend starting sends each cycle before its work item) and recording_outbox_pass_minutes (default 30, how long a hand-started `mousereach-send-recordings --once` pass may take).
  - watcher.recording_min_minutes (default 5), watcher.recording_min_frames (default 3000), watcher.recording_min_kb_per_second (default 5) - the recording check: a collage shorter, with fewer frames, or smaller per second than these is a failed recording, set aside in Processing/Review/_Problematic with a reason file and never cut (docs/RECORDING_ISSUES.md).

---

## 2. Splitting a collage into one video per mouse

HOW COLLAGES ARE SPLIT AND NAMED - AS THE CODE ACTUALLY DOES IT TODAY

Where the work happens

Two different watcher programs exist. Each machine runs exactly one of them, chosen by a single setting in that machine's own configuration file at ~/.mousereach/config.json, under the "watcher" section, key "mode" (config.py:676). If mode is set to "processing_server", the machine runs ProcessingOrchestrator. Any other value - and the built-in default is "dlc_pc" - makes it run DLCOrchestrator (watcher/cli.py:298-303). All collage splitting lives in DLCOrchestrator; ProcessingOrchestrator contains no cropping code at all. A second setting, watcher.also_process (config.py:678), decides whether that same machine ALSO runs the behaviour algorithms locally after pose estimation; it has no effect on cropping.

Where collages are found

The watcher polls a folder on the shared network storage. The folder is not called "unprocessed" - the code builds it as NAS_ROOT/Unanalyzed/Multi-Animal (config.py, `MULTI_ANIMAL_SOURCE`), where NAS_ROOT comes from the machine's config key "nas_root"; there is no fallback, so with that key missing the folder is unset (config.py, `NAS_ROOT`). Any file there with extension .mkv, .avi, .mp4, .mov or .wmv is treated as a candidate collage (watcher/state.py:27, 75).

Name checking happens before anything else

Every newly seen collage has its file name validated (watcher/validator.py:103-229). The name must be DATE_ID1,ID2,ID3,ID4,ID5,ID6,ID7,ID8_TRAYRUN.ext, for example 20250101_CNT0101,CNT0102,CNT0103,CNT0104,CNT0105,CNT0106,CNT0107,CNT0108_P1.mkv. The date must be eight digits, be a real date, and not be in the future. There must be exactly eight comma-separated mouse identifiers, each one letters followed by at least four digits. The trailing label must be one of the letters P, E or F followed by digits (P for the pillar tray, E for easy, F for flat). At least one of the eight positions must be a real mouse. A collage that fails any of these is physically moved into a quarantine folder alongside a small text file recording why, and is marked quarantined in the watcher's own bookkeeping database (watcher/state.py, watcher/validator.py quarantine_file). Released from quarantine (see the update "a file released from quarantine is taken back in"), its name is checked again on the next scan. A collage that passes is recorded, then re-checked on later polls until its file size has stopped changing, at which point it is marked ready to crop (watcher/watcher.py:76-82).

When cropping actually runs

Cropping is the LOWEST-priority job the graphics-card machine does. On each cycle it first stages already-finished work back to the network, then runs pose estimation on any single-mouse video waiting for it, and only if both of those queues are empty does it pick up a new collage (watcher/orchestrator.py:530-580). Before starting, it claims the collage in a shared database (the pipeline_collages table of watcher_central.db on the shared root) so two machines cannot crop the same one. This fails closed: a node that cannot obtain a claim does not crop, and a collage whose children are all already finished or held for review is not cropped at all. See "extra GPU nodes cannot re-pose finished videos, spin on collage claims, or touch Processing/Posed" at the end of this document.

The cropping step itself

The collage is copied - copied, not moved - from the network folder to a scratch folder on the machine's own fast disk, at PROCESSING_ROOT/watcher_working (watcher/orchestrator.py:146, 741-745). The original stays on the network untouched; nothing in the watcher ever moves or deletes it. (A separate archive_collages function, reachable only from the hand-run command `mousereach-prep --archive` and never from the watcher, moves a collage to Analyzed/Multi-Animal - only when every single-animal video cut from it is filed with the current versions and has no review pending, the watcher's own retire_completed_collages rule; see "the hand crop tools use the claim; prep --archive moves only finished collages" near the end of this document.)

crop_collage then does the split (video_prep/core/cropper.py:105-184). It reads the eight mouse identifiers out of the file name and pairs them, strictly in order, with eight fixed rectangles: four across the top row and four across the bottom, each 480 pixels wide and 540 tall, which assumes the collage is exactly 1920 by 1080 (video_prep/core/cropper.py:39-48, 129). The cropper itself does not check the resolution of the incoming file; the watcher does before it calls it (see "a recording of the wrong frame size is not cut" at the end of this document). For each occupied position it shells out to ffmpeg with a crop filter and writes an .mp4 (video_prep/core/cropper.py:149-158). Video is re-encoded (only audio is copied through). Failures are recorded per position and the other positions continue.

How the single-mouse files get their names

The output name is DATE_MOUSEID_TRAYLABEL.mp4 - for instance 20250101_CNT0101_P1.mp4 (video_prep/core/cropper.py:145). The date and the tray label are lifted straight from the collage's file name; the mouse identifier is the one whose turn it is in the comma-separated list, and its turn is set by which grid cell is being cut. So the identity of every single-mouse video comes from two things and two things only: the order the human typed the eight names into the collage's file name, and the fixed reading-order of the grid. No text is read off the image, and nothing cross-checks that the name in slot three really is the mouse filmed by camera three.

Empty positions

A position whose cohort digits are "00" means an empty box and is meant to be skipped with no video produced (video_prep/core/cropper.py:133-142). Empty positions are found by AnimalID.is_blank, which finds where the letters end, so any prefix length works (cropper.is_blank_animal).

Provenance written next to the collage

Immediately after cropping, a small record file named <collagename>_crop_manifest.json is written beside the collage (video_prep/core/cropper.py:178-182, video_prep/core/collage_provenance.py:189-243). It lists the collage, the date, the tray label, all eight identifiers, how many children were expected and how many were written, and for each of the eight positions its number, its mouse identifier, whether it succeeded, was skipped or failed, and its output file name. Writing it is best-effort - a failure here prints a warning and does not stop the crop.

Where the single-mouse videos go

This is where the real behaviour differs from the folder names people use in conversation. Each successful crop is registered in the watcher's bookkeeping database with its mouse identifier, project, cohort, subject, tray type and grid position (watcher/orchestrator.py:769-787). After cutting, the node keeps single_claim.KEEP_AHEAD (2) singles for its own GPU: each is put on the shared drive in its claim folder Unanalyzed/Single_Animal/.inflight/<machine>/ (_publish_cropped_single) and copied into its local DLC_Queue. Every further single is put, unclaimed, at the top of Unanalyzed/Single_Animal for any node to take (_hand_out_instead_of_keeping); this node's row for it is parked 'unresolvable' with a reason that begins 'in the shared singles folder for any node to take'. See 'a node keeps only what it starts' near the end of this document. Finally, the local scratch copies of the collage and the crops are deleted; the original collage stays untouched on the network.

Re-running a collage

If a collage is picked up again later - its file is still sitting in the intake folder, after all - each child is checked first. A child that has already moved past the earliest stages is left alone rather than being reset and re-queued. Only children in the states "discovered", "validated" or "failed" are re-driven (watcher/orchestrator.py:791-812). The shared drive is asked too, because this node's database may be new or rebuilt. If a child's archive folder holds its processing manifest, or its bundle is in the triage or deep-review queue (or that queue's .incoming build folder), the child is recorded in that state and not queued for pose. If every child is in that position, the collage is not cropped.

Other ways cropping can be started

The same crop_collage function is also reachable by hand: a command-line tool (video_prep/cli.py:38, 52, 104) and a graphical panel (video_prep/widget.py:264, 284). Those paths write the crops wherever the user points them and can optionally copy them into the pose-estimation queue and move the collages to an archive folder. They are not part of the automatic watcher flow.

---

## 3. Where the cropped videos go, and pose estimation

HOW CROPPING AND POSE ESTIMATION ACTUALLY WORK TODAY

The cast. Two watcher programs exist, and which one a machine runs is decided by a single setting in that machine's own settings file at ~/.mousereach/config.json: watcher.mode. Set to "dlc_pc" the machine runs the DLCOrchestrator (the crop-and-pose watcher); set to "processing_server" it runs the ProcessingOrchestrator (the analysis watcher). This section covers the crop-and-pose watcher only. Machines with graphics cards run it; the analysis node does not.

Two roots. Every path in the system hangs off two settings. nas_root is the shared network folder everyone can see. processing_root is the machine's own fast local disk. Folders under nas_root are shared; folders under processing_root are private to one machine.

Step 1 - noticing a collage. Every thirty seconds the watcher lists the shared folder Unanalyzed\Multi-Animal. Any new video file whose name parses correctly is recorded in the watcher's database. It is then watched until its size stops changing for a configured number of seconds (watcher.stability_wait_seconds), which is how the system avoids grabbing a recording that is still being written. Only then does it become eligible for cropping.

Step 2 - choosing what to do next. The watcher does exactly one job per cycle, chosen by a fixed priority order: finish videos whose pose is already done, then pose a video that is waiting, and only when nothing at all is in flight does it start cropping the next collage. So cropping is deliberately the lowest priority - the machine drains what it has started before opening a new collage.

Step 3 - cropping. Before touching the file the machine claims the collage in the shared coordination database (the pipeline_collages table of watcher_central.db on the shared root), so two GPU machines watching the same folder cannot crop the same collage twice. No claim means no crop. This covers a database that cannot be reached, a claim check that errors, and a claim another machine holds. A claim left unfinished for a day can be taken over, and a failed crop gives its claim back; the section "extra GPU nodes cannot re-pose finished videos, spin on collage claims, or touch Processing/Posed" at the end has the rules and the reasons. It then COPIES the collage from the network into a scratch folder on its own disk (processing_root\watcher_working) and verifies the copy by size. The collage on the network is not moved, renamed or deleted. The scratch copy is cut with ffmpeg into eight fixed rectangles - the recording is a 1920x1080 grid of eight camera views, two rows of four, each cell 480x540. Grid positions whose animal identifier has cohort "00" mean "no mouse here" and are skipped. Each surviving cell is written as its own mp4 named {date}_{animal}_{tray}.mp4, into the same scratch folder.

Step 4 - where the cropped singles go. Each single is registered in the watcher's database. The node keeps two singles (single_claim.KEEP_AHEAD) for its own graphics card: each of those is put on the shared drive in its claim folder Unanalyzed\Single_Animal\.inflight\<machine>\ and COPIED (with a size check) into the local folder processing_root\DLC_Queue. Every further single is put, unclaimed, at the top of Unanalyzed\Single_Animal for any node to take (see 'a node keeps only what it starts' near the end of this document). The scratch copies, and the scratch copy of the collage, are then deleted. Note what this means: the cropped singles do NOT go to any folder called Processing. Between cropping and the end of pose estimation, each single is on the shared drive (in .inflight\<machine>\ or at the top of Single_Animal) and in at most one node's DLC_Queue. If a single had already been cropped and taken past this point in an earlier pass, it is left alone rather than reset; the two exceptions the code deliberately re-drives are children recorded as "failed" and children recorded as merely "validated", the latter because that state means the copy into DLC_Queue never succeeded and no file exists anywhere.

Each child is also checked against the shared drive before it is queued. An archive manifest, or a bundle in a review queue, means the child is recorded as finished or held rather than posed again; a new or rebuilt node database cannot know that on its own.

A gap worth recording: the cropper is meant to leave a small provenance file beside the collage listing which child came from which grid position, but in the automatic path it is written beside the temporary copy in the scratch folder, so it never appears next to the collage on the network. Nothing downstream breaks, because the later retirement sweep falls back to reconstructing the child list from the collage filename.

Step 5 - pose estimation. When a single is sitting in DLC_Queue the watcher runs DeepLabCut on it, one video at a time, and tells DeepLabCut to write its output into that same DLC_Queue folder. The pose files (.h5, plus .csv) therefore land beside the video in DLC_Queue, not in a Processing folder. Which network is used is set in two places, neither of them in the code:
  - watcher.dlc_config_path in the machine's settings file names the DeepLabCut project's config.yaml. If it is unset or missing, nothing is posed and the video simply stays queued - it is not marked failed.
  - Which trained network inside that project - DeepLabCut calls these "shuffles" - is resolved in order from: an explicit argument, then watcher.dlc_shuffle in the machine's settings file, then the shuffle number parsed out of the dlc_scorer entry in the shared file pipeline_versions.json at the top of nas_root. For example, on a machine that does not set dlc_shuffle, a declared scorer ending in shuffle3_100000 means shuffle 3 is what runs. If none of the three sources names a shuffle, the code refuses to pose at all rather than accept DeepLabCut's silent default of shuffle 1, and it stops posing on that machine instead of failing the video, because an unresolvable model is a machine problem and not a video problem. After each video the code reads the model name out of the pose filename DeepLabCut just wrote and rejects the result if it is not the declared one, so a mismatched model cannot be handed downstream. Both safeguards exist so the watcher cannot quietly produce pose from an older model while the rest of the pipeline is calibrated for a newer one.
The watcher also re-checks the queue folder each cycle for pose files that appeared without its noticing - for instance after a crash mid-run - and records those videos as posed.

That only rescues a video whose pose file made it to disk. A watcher stopped DURING the pose left the video in 'dlc_running', which no job list selects, so it stopped moving for good - and silently, because the queue looked busy rather than broken. The same held for a video stopped mid-archive ('archiving') and a collage stopped mid-crop ('cropping'). Every watcher, before it takes on anything new, puts such work back where it came from: 'dlc_running' returns to the pose queue, 'archiving' returns to 'processed' to be filed again, 'cropping' returns to 'stable' to be cut again, and each is named in the log as it happens (`BaseOrchestrator._reclaim_orphaned_work`). This is safe rather than a guess about a live run because a named global mutex allows exactly one watcher per machine, so anything still sitting in one of those states at startup was left by a process that is already gone. A video stopped mid-ANALYSIS needs no rescue and gets none: both watchers already select 'processing', and the pipeline reuses whatever stage outputs already exist, so it resumes rather than restarts. `mousereach-watch-status` names anything caught this way, so it is visible even while the watcher is down.

Step 6 - what happens after pose, and the setting that decides it. watcher.also_process in the machine's settings file controls this:
  - also_process = false: the machine is finished. Every file belonging to that video - the mp4, the .h5, the .csv - is MOVED out of the local DLC_Queue onto the shared network folder Processing\Posed, and the video is recorded as done-on-this-machine with both recorded paths (video and pose) pointing at the staged copies. Some other machine picks it up from there and runs the analysis steps. This is the arrangement the plain description assumes.
  - also_process = true: the machine keeps the work. It stages the pose and the video into its local Processing folder, runs segmentation, reach detection, outcome detection and reach assignment there, and then archives the results from that folder straight to the network under Analyzed\{project}\{cohort}, deleting its local copies in both Processing and DLC_Queue. Nothing is ever staged to Processing\Posed.
On a machine configured with also_process = true, the crop-and-pose watcher in fact runs the entire pipeline, and the "hand off to the server" route is unused.

Step 7 - what eventually happens to the collage. It stays in Unanalyzed\Multi-Animal throughout everything above. It is removed only by the OTHER watcher - the analysis-server one - which runs a slow sweep every 3 hours (the first pass 3 hours after the watcher starts) over that folder. For each collage it works out the set of single-mouse children implied by the filename and checks whether every one of them has reached the final Analyzed output, was processed with the currently declared tool versions, and has no review outstanding. Only if all of that holds for every child does it stamp a completion record and MOVE the collage (and its provenance file, if one exists) to Analyzed\Multi-Animal, which the backup watcher can mirror to a backup location. It never deletes. So a collage still sitting in Unanalyzed means at least one of its children is unfinished, out of date, or waiting on a human.

Dropping a single-mouse video by hand into the shared folder Unanalyzed\Single_Animal works, and is the supported way to do it. The crop-and-pose watcher notices the file, records it, copies it onto its own disk and queues it for pose, and it goes through the rest of the pipeline like anything else. `mousereach-watch-process-animal` still exists and still works, but nobody needs it for this any more. A file dropped straight into a node's OWN DLC_Queue is picked up too, on the next cycle rather than only at the next restart; DeepLabCut's own by-products (a `..._labeled.mp4` beside a pose) are skipped rather than mistaken for unprocessed videos.

---

## 4. What each watcher actually does

HOW THIS PART OF THE PIPELINE ACTUALLY WORKS TODAY

There are two watcher programs in the code, and one machine runs exactly one of them. The choice is made at startup from that machine's own settings file (~/.mousereach/config.json), from the key watcher.mode. The value "dlc_pc" starts the first watcher; the value "processing_server" starts the second. The value "standalone" runs both on one machine (see "single-machine role" at the end of this file).

WHAT THE FIRST WATCHER DOES

The first watcher runs on a machine with a graphics card. Each cycle it scans two folders on the network drive: the collage intake folder (Unanalyzed/Multi-Animal) and the network folder Unanalyzed/Single_Animal (src/mousereach/watcher/watcher.py:60-72). Files whose names it cannot parse are moved to a quarantine folder (src/mousereach/watcher/state.py:110-124); a misnamed single is quarantined only once it has stopped changing, because moving a file mid-copy breaks the copy. It then picks one job per cycle. Priority order (DLCOrchestrator._select_work_item): file a locally analyzed video (also_process); run the local pipeline (also_process); stage a posed video to Processing/Posed (or run it locally); pose one queued single; adopt a single from Unanalyzed/Single_Animal; and, lowest, crop one collage. The numbered steps below follow one recording, not the priority order.

1. Crop one collage. It copies the collage from the network drive to a local scratch folder, cuts it into single-mouse videos, names each one by which mouse it contains, registers each in its local tracking database, keeps two singles for its own graphics card (each put in its claim folder Unanalyzed/Single_Animal/.inflight/<machine>/ and copied into DLC_Queue on its OWN LOCAL DISK), and puts every further single, unclaimed, at the top of Unanalyzed/Single_Animal for any node to take. The local scratch copies are then deleted; the original collage is left where it was (src/mousereach/watcher/orchestrator.py:711-866, and src/mousereach/config.py:149).

2. Run DeepLabCut on one queued single. Output lands beside the video in the same local DLC_Queue folder (src/mousereach/watcher/orchestrator.py:871-966).

3. What happens next depends entirely on one setting: watcher.also_process (src/mousereach/config.py:678).

   - watcher.also_process = FALSE: the first watcher MOVES the video, its pose file, and the accompanying csv from its local disk into the shared handoff folder on the network drive, Processing/Posed (the constant DLC_STAGING, src/mousereach/config.py:128; the move is src/mousereach/watcher/orchestrator.py:1246-1313). It marks the video "archived" as far as its own bookkeeping is concerned, and is done with it. This is the case the description assumes.

   - watcher.also_process = TRUE: nothing is ever handed off. The first watcher runs the entire rest of the pipeline itself, on its own machine, using the same code the server would use: segmentation, reach detection, outcome detection, reach assignment, a provenance manifest, the quality-control triage step, the review gate that can divert a video into the human triage queue or the deep-review queue, kinematic feature extraction (no database write: a results database pulls from Analyzed), and finally a filing of the whole bundle into the final Analyzed folder organised by project and cohort (src/mousereach/watcher/orchestrator.py:968-1187 and 1188-1245).

So the statement "cropping and DeepLabCut are all the first watcher does" is not accurate in either configuration. With also_process off it also performs the handoff move; with also_process on it produces the final scientific product.

Two further things the first watcher does that are easy to miss. It USED TO inherit a periodic housekeeping scan from the shared base class, running at startup and then roughly every 30 minutes, which walks the archived videos in its own database, reads each one's manifest out of the final Analyzed folder, and re-labels as "outdated" any video whose recorded tool versions no longer match the declared current versions or whose human review file is newer than its archived kinematics (`ReprocessingScanner.scan`). On a first-watcher machine that had no follow-through: the first watcher's job list has no entry for "outdated" videos, so a video re-labelled this way left the "archived" state and nothing on that machine ever picked it up again. Worse, the state was not inert - it synced to the results database (central_db), other nodes adopted it during startup recovery, and it came back as a pathless row on a machine that had no file for the video. The scan is gated on `handles_reprocessing`, which is true only for the second watcher, so the first watcher no longer marks anything outdated. Only the second watcher acts on "outdated" (`ProcessingOrchestrator._get_next_work_item`). Separately, single-mouse videos found sitting in the network Unanalyzed/Single_Animal folder are registered in the database at state "validated" (`WatcherStateManager.discover_new_singles`). The first watcher's job list has a branch for these videos. A single is registered only once it has stopped changing. The branch first claims it by renaming it into Single_Animal/.inflight/<machine>/, then copies it onto the node and queues it for pose. See "videos can be dropped into either Unanalyzed folder at any time" at the end of this document.

WHAT THE SECOND WATCHER REQUIRES BEFORE IT WILL TOUCH A VIDEO

The second watcher runs on the server. It has exactly one source of new work: the network handoff folder Processing/Posed. Each cycle it globs that folder for DeepLabCut output files, and for each one it requires a matching video file with the same name to also be present in that same folder before it will register the video at all. If the video's filename does not parse, the video is quarantined instead (src/mousereach/watcher/orchestrator.py:1363-1372; src/mousereach/watcher/state.py:212-300). It does not scan the network Unanalyzed/Single_Animal folder, and it does not walk the final Analyzed folder looking for work.

Before copying a registered video in, it takes a claim: it creates a marker file named after the video, containing its own hostname, in a hidden .claims subfolder of the handoff folder. The create is exclusive (watcher/claim_marker.py), so when several machines race exactly one succeeds; a machine that loses leaves the video out of its choices for 10 minutes and takes the next one in the work order. The holder keeps the claim while the video's files are in the handoff folder -- through analysis, review and failure -- and lets go after archiving has removed them. A sweep every 10 minutes makes the claims match what the machine holds: it claims any video in the handoff folder that it has in hand (taken in and not given back -- in analysis, review, failed or filed) and that has no claim, and lets go of a video that has left the folder or is waiting again (a lifted review hold goes back as 'dlc_complete' for a fresh run, which any machine may take). Another machine's claim is broken only when that machine has stopped writing its status report for 3 hours by the file server's clock, never for its age (`ProcessingOrchestrator._claim_video`, `_sweep_posed_claims`). This claim exists only to stop two PROCESSING machines watching the same handoff folder from grabbing the same video. It is not a check against the first watcher: the first watcher never reads or writes those markers, and the second watcher never reads the first watcher's own collage-level claims, which live in the pipeline_collages table of watcher_central.db on the shared root and are only created by the first watcher (src/mousereach/watcher/orchestrator.py:721-727 versus the second watcher's constructor at :1326-1361, which never builds a coordinator).

There is therefore no explicit "is the other watcher still working on this?" check anywhere. What keeps the two apart is the shape of the handoff: the first watcher holds the files on its own local disk until DeepLabCut has finished, and only then moves them into the shared folder. Two caveats. First, the move is implemented as copy-to-the-final-name then delete the source (src/mousereach/watcher/transfer.py:108-130), and discovery only tests that the names exist - there is no wait for the files to stop growing. A partially copied video is visible under its finished name. The subsequent intake copy compares source and destination sizes and rejects a mismatch (src/mousereach/watcher/transfer.py:85-95), which usually turns such a race into a failed intake rather than a truncated file being analysed, but that is an after-the-fact guard, not a wait. Second, on a machine with also_process = true nothing is ever staged, so no contention arises there at all.

Once a video is claimed, its files are copied - copied, not moved, so the handoff folder keeps a copy - into a folder named Processing on the SERVER'S OWN LOCAL DISK (<processing_root>\Processing; the constant is built from the processing_root setting, src/mousereach/config.py:152). All algorithm work happens there. This is a different place from the network Processing zone under nas_root, despite the identical folder name.

What the second watcher does NOT check before running the algorithms: it does not verify that the pose file was produced by the currently declared DeepLabCut model. There is no version comparison anywhere in the run-the-algorithms path (src/mousereach/watcher/orchestrator.py:1811-2120). The only thing resembling a version check at this point is tie-breaking: if a video has more than one pose file, the code prefers the one from the declared model, and otherwise takes the newest and logs a warning that the video should be re-posed - but it still proceeds (src/mousereach/pipeline/manifest.py:89-134). Version currency is checked later and after the fact, by the staleness scanner walking already-archived videos in the Analyzed folder.

The second watcher's full job list, in priority order, is: archive a finished video to the network drive (first so results reach the share continuously); retry a video that failed on this node, at least an hour after its last failure (RETRY_FAILED_AFTER_S), while its error count is below watcher.max_retries; take in a newly discovered video from the handoff folder; run the algorithms on a video sitting in its local Processing folder; and re-run an "outdated" video (`ProcessingOrchestrator._select_work_item`). Within each kind of job, which video goes next follows the configured work order (docs/WORK_PRIORITY.md; including session lists and "not until nothing else is waiting" work, which comes last everywhere). For that last case, if the staleness scanner decided the video genuinely needs a NEW pose, the server cannot help - it has no suitable graphics card. It holds those videos in 'outdated', names them once in the log, and lets the videos that CAN be re-run here through - so one un-poseable video no longer blocks the rest of the queue. Otherwise it pulls that video's pose file and video back out of the Analyzed folder into its local Processing folder and re-runs from the earliest stale stage (:1540-1605). Its local Processing folder is also refilled from a third direction: every 2 minutes, on its own clock, it scans the two human review queues and moves any bundle a human has finished clearing back into Processing so the pipeline re-runs it (:1388-1397; src/mousereach/watcher/review_return.py:118-260). The review queues are shared storage, so when more than one node runs this scan, every queue mutation (return, retire, divert, a route-to-queue question or move) first takes a per-video claim marker in Review/.return_claims/ -- an exclusive create, so exactly one node's claim succeeds (watcher/claim_marker.py); the marker names the holding process (id and start time), so another live process of the same machine is refused too and a crashed process's claim is taken over (`claim_marker.take(..., process=this_process())`) -- by renaming the old marker to a name of its own first and deleting it only if it still names the ended process, so two processes that both saw the crashed holder can never both end up holding the claim; a marker of the same machine that names no process (an older version's) counts as another process's until it is `claim_marker.LEGACY_MARKER_TAKEOVER_S` (one hour) old, so an old review window and an updated watcher never both hold it; and within a process the claim is counted per thread so a route started by the scan does not drop the scan's claim; broken only when its holder has stopped writing its status report for 3 hours by the file server's clock, never for its age; no claim is needed when no shared root is configured, and none is taken (the move is skipped) when the claim folder cannot be made (review_return.py, _claim_return). Intake is throttled by watcher.max_local_pending (default 2): once that many videos are sitting in the local Processing folder, no new videos are taken in until one is analysed, archived or cleared (:1444-1465). WHY 2: intake is visited before the pipeline, so with 200 the server took videos in for hours before analysing any, and every video it held was one no other node could take.

---

## 5. Checking the pose file, and what happens to old results

HOW THIS PART OF THE PIPELINE ACTUALLY WORKS TODAY

Vocabulary, so nothing below is guesswork:
- "pose file" = the DeepLabCut output, a .h5 file recording where each tracked body part sits in every frame. Its filename embeds the model that produced it, e.g. 20250101_CNT0101_P1DLC_resnet101_ExampleJan1shuffle3_100000.h5. That embedded string is called the "scorer".
- "manifest" = a small text file written next to a video after it is processed, named <video id>_processing_manifest.json. It records which scorer and which algorithm versions were used.
- "the version declaration" = one file, pipeline_versions.json, at the root of the pipeline tree on the network drive. It names the scorer and the four algorithm versions that count as current right now.

WHICH PROGRAM DOES THIS
One program, mousereach.watcher, runs on every machine. What it does is decided by watcher.mode in that machine's ~/.mousereach/config.json (config.py:676): "processing_server" builds the ProcessingOrchestrator, anything else builds the DLCOrchestrator (watcher/cli.py:298-302). A second setting, watcher.also_process (config.py:678), lets a graphics-card machine run the analysis algorithms itself instead of handing them off; when it is true the DLCOrchestrator runs a near-copy of the same pipeline code locally (orchestrator.py:968). So "the second watcher's job" is really "the analysis half of the program", and it runs on a processing_server-mode node always and on a graphics-card machine when watcher.also_process is true.

1. DOES A POSE FILE EXIST? — yes, checked, every time
Before the algorithms run, the code resolves the pose file through `resolve_pose_input` (in `watcher/locate.py`, which holds every "is this claimed path a real file?" helper). It tries the path recorded in the watcher's database; if that is blank or is not a real file it globs the working folder for <video id>DLC*.h5. It deliberately asks "is this a file?" rather than "does this path exist?", because an empty string in Python turns into the current directory, which exists — that exact bug once fed a directory to the algorithms as a pose file and dumped videos into the human review queue (the comment at orchestrator.py:48-89 records it). No real file means the video is marked failed with "DLC h5 not found" and nothing else runs (orchestrator.py:1837-1839; the graphics-card copy at 992-996). Two other doors have the same guard: the path that pulls a finished video back for re-running does not run without a pose either -- but it no longer fails the video for it (`_no_pose_for_reprocess`): a pose found only in the video's review bundle puts the video in that queue's state, a video still in Analyzed is marked as needing a new pose (the GPU nodes are asked for one), and only a video with neither pose nor video file is marked failed, saying so, and the path that returns a human-cleared video from the review queue refuses to return it rather than re-run it blind (review_return.py:152-159). Note the check is only "a readable file is there" — it does not open the file or judge whether it is complete.

2. IS THE POSE CURRENT? — checked, but only for already-finished videos, and from the manifest, not the file
About every thirty minutes (a wall-clock timer, 30 minutes after the previous scan -- reprocess_scan_interval_seconds, which config.json cannot set; the review-return scan runs on its own much shorter cadence, since it is a cheap queue listdir while this sweep walks the whole archive) the processing side runs a sweep called the ReprocessingScanner (orchestrator.py:1341, 1373-1382). It walks the videos its database lists as 'archived' — videos that already completed and were moved into the final Analyzed output tree (reprocessor.py:97) — and then re-checks the rows already marked 'outdated', un-marking any whose versions compare current again (the two-way door; without it a declaration accident could mark rows forever). Rows carrying an explicit `mark_reason` (hand-marked targeted re-runs, e.g. of videos a compatible-version bugfix applies to) are never un-marked; scanner marks write no reason. For each it loads that video's manifest (reprocessor.py:106) and compares it to the version declaration (versions.py:138-195):
- scorer differs -> the video's ANALYSIS is stale, because segments, reaches and outcomes were computed from the older pose. Whether the POSE has to be made again is a separate question, and the scanner asks it: it indexes the pose files in the Analyzed tree once and checks whether a pose from the declared scorer already exists for that video. If it does, the scope is 'segmentation' - every post-DLC stage re-runs against the pose that is already there, and no GPU is used. If it does not, the scope is 'full' and the video genuinely needs re-posing;
- one of segmenter / reach detector / outcome detector / kinematic extractor differs -> stale from that stage onward, and the re-run reuses the still-current earlier outputs (reprocessor.py:35-42, orchestrator.py:1846-1853). Exception: a manifest version listed under `compatible_versions` for that stage in `pipeline_versions.json` does NOT stale the video (versions.py) -- this is how a bugfix bump whose output only changes for pathological videos (which get re-marked by hand) avoids marking the whole corpus outdated;
- a human review the archived kinematics have not APPLIED also triggers a re-run of kinematics alone, so the reviewer's corrections reach the results and the central database. "Applied" is decided by content identity: the manifest records which review the extractor applied (reviewed_at + sha256, stamped by record_kinematic_version), and the scanner compares that stamp against the resolved review. A file-mtime comparison is not used, because it mixes two clocks -- SMB-written reviews carry the NAS server's clock, archived features keep the local clock -- and a NAS clock skew could make every fresh re-run look staler than the review it had just applied, reprocessing reviewed videos in a loop. Legacy manifests without the stamp fall back to the review's in-file reviewed_at vs the manifest's created_at (same process clock), and only lastly to mtimes;
- a video whose archived segmentation is HUMAN-authored (segments boundary_source == "human") is exempt from segmenter-version staleness, on both the mark side and the un-mark door: a human's cuts are facts about the video, no segmenter release stales them, and the re-run preserves rather than re-cuts them -- so before this exemption the manifest kept recording the old segmenter version and the scanner re-marked such videos after every single re-run, sweeping the same video into the versioned Archive over and over.
Videos found stale get the database state 'outdated' plus a 'reprocess_scope' (reprocessor.py:150). The same sweep is what "mousereach-version-check" prints, and "--mark" is the manual way to trigger it (watcher/cli.py:1231-1290).
Three things this does NOT do, which matter:
- It inspects the pose file only to answer "does a pose from the declared model already exist?", and only when the manifest names an older model. It still never opens a pose file or judges its contents. If the manifest is absent the video is counted "no_manifest" and skipped. Where the manifest and the file on disk disagree, the manifest still wins on the question of what produced the current results - which is correct, because that is what it records. It is not corrected in place; the reprocess run rewrites it with the pose that actually ran, which is the only honest way for it to change.
- Videos on their way through for the first time are never checked. The pipeline function itself (orchestrator.py:1811) has no version comparison anywhere in it. A fresh video is analysed with whatever pose the graphics-card machine produced.
- If either side of a comparison is an empty string, that component is treated as current (versions.py:159, 167, 183). An unset "dlc_scorer" in pipeline_versions.json makes the pose-currency check a silent no-op with no warning.
Videos deliberately locked for a publication are put in the state 'crystallized', not 'archived', so the sweep never sees them (versions.py:242, reprocessor.py:164).
One related safeguard falls short of a check: when a video has pose files from two models side by side, select_pose_file prefers the one matching the declared current scorer; if none matches it takes the newest, logs a warning that the video should be re-posed, and proceeds anyway (manifest.py:89-135).

Bench-sheet disagreement ROUTING of filed videos is NOT part of the watcher. What the watcher does is compare each video it analyses with a hand-scores FILE, if one is configured -- right before the review gate (`_hand_score_precheck`, `watcher/hand_scores.py`; see "the hand-score check runs before triage, not before filing") -- and MouseReach runs exactly as before with no such file. Comparing already-filed videos with the sheets stays an integrator's job -- a database tool that holds both -- and MouseReach must run with no such tool present. What MouseReach provides is the generic command `mousereach-route-to-queue` (watcher/route_cli.py): flag specific segments of an archived video and move it into the triage or deep-review queue with a recorded reason, through the same route_to_queue the pipeline uses itself. Whatever decides a video needs a person asks through that command; the watcher never reaches into another tool's environment or database. Likewise the central-database sync (sync/database.py) is configuration (`central_db`), absent by default, and cross-node coordination lives in MouseReach's own watcher_central.db on the NAS root.

3. WHAT HAPPENS TO THE OLD FILES - superseded, not overwritten
For a video marked outdated with a narrow scope, the second watcher copies every file whose name starts with the video identifier from Analyzed down to the local Processing folder — a copy, so the originals stay where they are (orchestrator.py:1574-1577). The algorithms re-run and overwrite the copies. Then the finished set is moved back to Analyzed/<project>/<cohort> by archive_video. A bare move onto the same filename would silently replace the previous generation. Archive_video calls supersede_video_outputs FIRST whenever anything for that video is already at the destination: the earlier generation is swept, checksum-verified, into the versioned Archive tree, and if that sweep reports any failure the archive REFUSES to proceed rather than move new files on top of old ones. The video itself and any ground-truth or human-review file are deliberately left in place, so a review still travels with its video. A file that is identical to the archived one (same size and time, or the same SHA-256 when the times differ) is not swept either: a re-run copies the video and pose down and hands them back unchanged, and sweeping them stored a duplicate pose per re-run and cost needless copying time.
The old pose file is the one exception, and only by accident: it is never moved or deleted. Because the model name is part of the filename, a new-model pose lands beside the old one and both stay.
For a video marked outdated because the pose model changed AND which has no pose from the declared model on disk (scope 'full'), the processing node does not do the copy-down. The ask travels over shared storage instead (src/mousereach/watcher/repose.py): right after each version scan the node writes one small request file per such video into Processing/Repose_Queue/; any graphics-card watcher pulls a couple at a time (claiming each by an atomic rename into Repose_Queue/.inflight/, copying the archived mp4 into its own local DLC_Queue, and queueing it for pose by the ordinary transitions, archived -> outdated -> dlc_queued); when the new pose lands in Processing/Posed the processing node ADOPTS it -- the row stays 'outdated' but its scope narrows to 'segmentation' and its recorded pose path points at the staged file -- and the copy-down route below re-runs every post-DLC stage against it, with the archived results folder (human segmentation and reviews included) copied down beside it. The request file is the idempotency key: it exists, queued or inflight, from publish until adoption (or until a GPU node that also processes archives the result itself), the GPU node heartbeats it while it holds the video, and a request nobody has touched for a day returns to the queue. Nothing is pushed to any machine; a lab with one GPU PC and a shared drive publishes and consumes on its own drive. Videos whose manifest names an old model but which DO have the declared pose on disk are not in this category at all: they get scope 'segmentation' and take the ordinary copy-down route below.
Be careful with the word "archive" in this code: the watcher's archive step means "move the finished outputs from the working folder into Analyzed/<project>/<cohort>", which is the live current-results location, not a historical store.

4. THE ARCHIVING CODE THE DESCRIPTION DESCRIBES DOES EXIST - and the watcher now calls it
mousereach/archive/supersede.py does exactly what the description says should happen. supersede_video_outputs (supersede.py:161) moves a video's about-to-be-replaced pose and algorithm outputs into a separate Archive tree at <pipeline root>/Analyzed/Archive, organised as "DLC Model <generation>/<seg…_reach…_out…_asn… version stack>/" so one pose is stored once per model generation while many algorithm variants live under it. Every move is checksum-verified: copy, compare sha256, and only then delete the source (supersede.py:105-128). It never overwrites: an identical file already there (under the base name OR any existing .N version) means the incoming copy is simply dropped, and a genuinely different same-named file is saved as .1, .2 and so on. The video itself, the ground-truth file and the human review file are explicitly never archived (supersede.py:55-57, 204-206), matching the rule that human judgements are facts about the video and stay with it.
It now has two callers: archive_video (archive/core.py), which is the watcher's own filing step, and pipeline/reprocess_to_current.py:293-294, a hand-run bring-one-video-up-to-the-current-stack tool with no command-line entry point. It has to be invoked by hand, and only does the archiving when called with finalize=True and only for videos the review gate judged clean; held videos are staged into a review queue instead and their old outputs are left untouched (reprocess_to_current.py:66-108, 280-300).

NET EFFECT
Existence of the pose file is properly guarded on every route into the algorithms. Currency of the pose is checked only as a background sweep over already-finished videos, from a text record rather than the file, and can be inert if the version declaration leaves the scorer blank. When a re-run happens inside the watcher, the previous generation's results are now swept into the versioned Archive tree first, checksum-verified, and the archive refuses to proceed if that sweep fails -- so what an earlier model produced for a video remains recoverable.

---

## 6. Reprocessing, and what happens to human review files

HOW SENDING AN OUTDATED VIDEO BACK FOR REPROCESSING ACTUALLY WORKS TODAY

Vocabulary first, because the folder names in the code are not the words people use.
- "Processing" in the reprocessing code means the machine's OWN local scratch folder: <processing_root>/Processing, where processing_root comes from that machine's ~/.mousereach/config.json (config.py:56-57, 152). There is also a shared network folder called Processing that holds the post-pose staging area (Processing/Posed), the failures folder and the two human-review queues; cropped single-mouse videos wait in Unanalyzed/Single_Animal (config.py:116, 128, 164-166). These are different places with the same name.
- "Analyzed" is the finished-work tree on the network, organised by project and cohort (config.py:123). In practice it holds two kinds of folder side by side: cohort folders such as Analyzed/GrantA/PROJA/PROJA_03/ containing the video, its algorithm outputs and any human files, and, where a bulk pose job has been run, a pose-only tree such as Analyzed/GrantA/DLC Model 4/<cohort>/ containing the current-model pose files.
- Each machine keeps its own small SQLite bookkeeping database at <processing_root>/watcher.db (db.py:116-119), with a summary exported to a shared one on the network after each archive (orchestrator.py:2146).

STEP 1 - DECIDING A VIDEO IS OUT OF DATE
A scanner walks every video the local database calls 'archived' and reads that video's provenance file, <video>_processing_manifest.json, out of the Analyzed tree (reprocessor.py:100-113, 193-217). It compares that file against the declared current versions in MouseReach_Pipeline/pipeline_versions.json (versions.py:138-200). A video is out of date if the pose model differs, if any tracked stage's recorded version differs, or if a stage recorded no version at all. A video that is fully current is ALSO pulled back if a saved human review is newer than its kinematics output, so a reviewer's answer reaches the final data (reprocessor.py:114-136, 175-191).

The scanner writes no pipeline data (its only file is a cache of what it has read, version_scan_cache.json in the machine's own processing root; see "the version scan keeps what it has read across restarts"). It sets the database state to 'outdated' and stores a "scope": 'full' when the pose model changed, otherwise the earliest stale stage - segmentation, reach, outcome or kinematics - so that stage and everything after it re-run while current upstream results are reused (reprocessor.py:26-42, 149-157). This scan runs at watcher start-up and then on one wall-clock timer (30 minutes). It can also be run by hand with `mousereach-version-check --mark` (cli.py:1275-1285).

STEP 2 - WHAT HAPPENS TO AN OUTDATED VIDEO
Re-running an outdated video is the processing-server watcher's last priority, after archiving, the failed-video retry, intake and the pipeline (archiving comes first so finished results reach the NAS continuously instead of only when the staged supply runs dry).

If the scope is 'full', nothing is copied or moved and the video stays 'outdated'. 'full' means only "this video has no pose from the declared model anywhere in the archive" - a manifest naming an old model is not enough on its own. The row is no longer forced to 'dlc_queued': that reached no graphics-card machine (the DLC queue folder is local to each node) and did reach cross-node recovery, where the state became a pathless row that crashed the stager. Videos in this state are listed in the log once, and a re-pose request for each is published to the shared Processing/Repose_Queue folder after every version scan, for any graphics-card watcher to pull (section 5 describes the round trip; watcher/repose.py implements it). When the new pose is staged back, the row's scope narrows to 'segmentation' and the ordinary copy-down re-run below takes over. On a DLC machine the pose handler now resolves the video file rather than trusting the recorded path, and a video with no file on that node is recorded 'unresolvable' instead of failed-and-retried.

If the scope is anything else, the watcher picks the pose to re-run against -- a pose the row already points at (a freshly staged one from the declared model, adopted by the re-pose round trip) first, then a declared-model pose in Processing\Posed, and only then the video's results folder and the same cohort folder of each DLC Model tree, with a search of the whole Analyzed tree only when no declared-model pose is there (the walk takes minutes per re-run) (preferring the declared current model, else the newest - manifest.py:90-124) -- and copies two folders' worth of files into the local Processing folder, verifying every copy: from the pose file's own folder only the DLC files, and from the video's results folder (Analyzed/<project>/<cohort>) everything whose name begins with the video id, the video, the previous outputs and any human files included (orchestrator.py _reprocess_copy_set). Nothing is deleted from Analyzed - this is a copy, so the archived set stays intact until a re-archive overwrites it. The state is forced to 'processing' and the standard algorithm run starts immediately, skipping the stages upstream of the stale one (orchestrator.py:1581-1602, 1843-1853).

When the declared current pose files live in a separate pose-only tree, the pose comes from one folder and everything else from the video's results folder; that two-folder copy set (added after a pose-folder-only copy re-segmented away a reviewer's hand-set cuts) is what puts the video, the older pose and any human files beside the new pose in Processing.

A second, entirely separate route exists for bringing videos current by hand: pipeline/reprocess_to_current.py. It never uses Processing at all - it copies the pose into a temporary folder, runs the algorithms there, and on request moves the results back beside the video, first moving the previous generation's outputs into a version-stamped Archive tree (reprocess_to_current.py:156-160, 285-321).

STEP 3 - HUMAN FILES
There are two human file types, not three. Ground truth is <video>_unified_ground_truth.json. Both the causal review tool and the fast triage review tool write the same file, <video>_causal_review.json - a segment counts as resolved when that file's record for it says it was reviewed (triage_status.py:16-18). The separate <video>_triage.json is the algorithm's own quality verdict, not a human file.

Nothing in any reprocessing path deletes either human file. A review written only into the transient triage bundle could still be lost, because returning a cleared bundle MOVES its files onto one node's LOCAL disk and removes the directory, so reviews are written to {NAS}/review_records/reviews/ at save time, before the working copy, and that copy belongs to no bundle's lifecycle. The version-driven reprocess only copies. The archiving step moves every file starting with the video id from Processing into the cohort folder, so human files travel with everything else (archive/core.py:144-190). The one routine that deliberately clears out old outputs - the versioned "supersede" move, called by the watcher's own filing step (archive/core.py, archive_video) and by the manual bring-current tool - carries an explicit never-touch list containing the ground-truth file, the causal-review file and the video itself, and records them as kept (archive/supersede.py). It also keeps a segments file whose cuts a person set (boundary_source "human") unless that person's own newer cuts replace it, and filing then refuses to put the algorithm's cuts over it (the Easy and Flat trays, which are never cut, are the one exception: there the whole-video span replaces it; see the section on bulk re-run paths). The only deletions in this area are queue bookkeeping files when a cleared bundle leaves a review queue (review_return.py:36-37, 166-170), staging copies after archiving (orchestrator.py:1225-1231, 2151-2158). (A manual reset helper that removed algorithm outputs, pipeline/core.py, was removed together with the old Run Pipeline processor.)

Do the human files travel with the video? Only on one of the two return routes. When a person clears a video that was held in the triage or deep-review queue, every file in that bundle - review file, ground truth, clearance marker - is MOVED into the local Processing folder, minus the two bookkeeping files, and the video is set back to 'processing' (review_return.py:118-214). On the version-staleness route they travel too, because the copy set takes everything beginning with the video id from the results folder (only the DLC files from the pose folder).

That mostly does not matter, because the code goes looking for the review rather than relying on it having travelled. Both the gate that decides whether a video may proceed and the kinematics step search for <video>_causal_review.json in the working folder, in that video's triage-queue bundle, and in the folder holding the canonical video, taking the newest hit (causal_review_io.py:52-87; review_gate.py:104-117; orchestrator.py:2067-2073). Ground truth is looked up differently: through an index built by scanning only the improvement working area and the network Processing folder (causal_review_io.py:384-386, 419-429). The Analyzed tree is not scanned, so ground truth archived beside a video is invisible to the gate's "fully human-certified" shortcut unless a copy also exists under one of those two roots.

STEP 4 - THE RE-RUN ITSELF
The re-run regenerates the algorithm outputs from scratch; it does not preserve the human flags that were written into the old algorithm files. The human decision lives in the review file and is re-applied at the very end: the gate treats a segment as resolved if the review says so, and the kinematics step passes the review file to the feature extractor so the human's outcome and chosen causal reach replace the algorithm's, with the algorithm's originals kept alongside for provenance (review_gate.py:96-101; orchestrator.py:2067-2078; causal_review_io.py:298-345). If the video comes out clean it goes to 'processed', gets archived into Analyzed/<project>/<cohort>, and the database tool pulls its kinematics from there (neither the watcher's filing nor bring-current pushes anything into a database). If anything is still unresolved, the whole bundle is moved back out to the triage or deep-review queue and nothing reaches kinematics or the database (review_gate.py:191-222).

HOW A REVIEW IS RE-ATTACHED AFTER A RE-CUT
A review is re-attached by frames, not by segment number. `index_review_by_segment` (causal_review_io.py) matches a review to the CURRENT segmentation on frame overlap, ignoring the numbers: it needs 50% overlap, requires the best candidate to beat the runner-up by 15%, and DROPS a review whose frames straddle two segments or match none, saying so in its notes rather than guessing. `resolve_truth_layers` threads the current segments into it, and the kinematics extractor calls that. So a re-cut no longer stamps a human judgement onto footage nobody looked at.

The resolver also reads the durable store: a review that outlived its bundle but whose video is not archived yet is in none of the two NAS review queues or the caller's processing dir, and without the durable store the extractor would fall back to the algorithm's answer while the human's sat unread. The durable store is the lowest-priority layer in that stack (any live copy still wins, since a reviewer may have edited it).

The corpus index stores segment_span, the human's chosen causal reach and their answers, so a review whose file is lost is reconstructable. A module that guards human decisions across a re-run does exist, and reports rather than silently drops decisions whose segment vanished (clear_guard.py:1-18), but it is wired only into the bundle re-staging tool (staging.py:340), not into the watcher pipeline.

CONFIGURATION THAT CHANGES ANY OF THIS
- watcher.mode ('dlc_pc' or 'processing_server', config.py:676): selects which watcher class runs. Only the processing-server watcher acts on 'outdated' videos and returns cleared review bundles; only the DLC watcher consumes 'dlc_queued'.
- watcher.also_process (config.py:678): on a pose machine, run the algorithms locally straight after posing and archive directly, instead of staging for another machine.
- processing_root and nas_root in ~/.mousereach/config.json (config.py:56-57, 99-105): set the local scratch Processing folder and the network tree respectively. If nas_root is left unset every derived path - staging, Analyzed, the review queues - is unset too, and the tools say so.
- watcher.dlc_shuffle (config.py:665-667): if unset, the pose model used is taken from the declared dlc_scorer in pipeline_versions.json, so producer and version checker cannot disagree.
- MouseReach_Pipeline/pipeline_versions.json: the declared current versions. Editing it is what makes existing videos outdated on the next scan.

---

## 7. Running the algorithms, and what happens when one fails

HOW THE ALGORITHMS ACTUALLY GET RUN, AND WHAT HAPPENS WHEN ONE DOES NOT SUCCEED
(code root: <repo>, branch master)

Line numbers in this block are stale: find the code by the function or constant named beside each reference. A 'failed' video is picked up again: the processing watcher retries it after a wait, up to watcher.max_retries times, and a filed video whose re-run fails for good goes back to 'archived' (see "a filed video whose re-run fails stays filed"). A returned video does not re-run from segmentation: it resumes just after the step that sent it (see "a returned video resumes just after the step that sent it").

WHICH MACHINE RUNS THE ALGORITHMS
Each machine has a file ~/.mousereach/config.json with a "watcher" section. Two settings decide the behaviour here:
- watcher.mode: "dlc_pc" (the GPU machines that crop collages and run DeepLabCut) or "processing_server".
- watcher.also_process: only meaningful on a GPU machine. False means "after posing the video, put it on the NAS in Processing/Posed and let the server take it". True means "after posing the video, run the whole analysis here as well".
A missing also_process key defaults to false (src/mousereach/config.py:678). Both machine roles contain a full copy of the analysis sequence: ProcessingOrchestrator._run_pipeline (orchestrator.py:1811) on the server, and DLCOrchestrator._run_local_pipeline (orchestrator.py:968) on a GPU machine. The two are near-identical, step for step.

THE SEQUENCE, IN ORDER
Before anything runs, the code resolves the DeepLabCut pose file for real: it uses the recorded path only if it is an actual file, otherwise it searches the working directory for {video}DLC*.h5, and returns nothing rather than a placeholder. If there is no pose file the video is marked 'failed' and the run stops (orchestrator.py:1830-1841). This guard exists because an empty path once resolved to the current directory, which "exists", and videos were pushed into the human review folder in bulk as a result.

1. Segmentation - splits the video into per-pellet segments (orchestrator.py:1856).
2. Reach detection (orchestrator.py:1909).
3. Outcome detection - what happened to each pellet (orchestrator.py:1939). Skipped entirely if the filename says tray type E or F.
4. Reach assignment - which reach caused that outcome (orchestrator.py:1973). Also skipped for tray types E and F. It runs before the gate on purpose, because the gate treats "pellet was touched but no reach was credited" as a question for a human.
5. A provenance manifest recording which tool and model versions produced the outputs (orchestrator.py:1989).
6. An automatic quality check across all the outputs, which returns either 'auto approved' or 'needs review' and stamps that verdict into each output file plus a {video}_triage.json record (orchestrator.py:2009).
7. The gate (orchestrator.py:2047, implemented in src/mousereach/watcher/review_gate.py). Nothing reaches kinematics or the database until the gate says clean.
8. Only if clean: kinematic feature extraction, applying any saved human review corrections, then a write into the results database (central_db) (orchestrator.py:2057-2103). The video is then marked 'processed' and later archived.

On a re-run triggered by a tool version change, the code can start from the first stale stage and reuse the earlier outputs instead of recomputing them (orchestrator.py:1846-1854).

WHAT THE GATE DECIDES (review_gate.py:68-101)
- If ground truth marks the whole video as exhaustively scored by a human, it is clean regardless of anything the algorithms flagged.
- Else, if segmentation is unusable, DEEP REVIEW.
- Else, if the automatic quality check said 'needs review', DEEP REVIEW.
- Else, if any segment is still flagged and unanswered, TRIAGE.
- Else, clean.
A segment counts as flagged when the outcome cascade marked it "triaged" or set flagged_for_review, or when the outcome says the pellet was touched (retrieved, displaced in the scoring area, displaced outside) but no reach in the assignment file is marked causal (src/mousereach/review/triage_status.py:70-95).

WHERE HELD VIDEOS GO
Both queues live on the NAS so any machine and the review tools can see them (src/mousereach/config.py:164-166):
- Triage queue: Processing/Review/triage
- Deep review queue: Processing/Review/deep_review
The whole bundle is MOVED out of the local Processing directory into a folder named after the video: the mp4, the pose file, and every algorithm output, plus a {video}_routing.json audit record and a {video}_manifest.json that lets the review tool open the video in place (review_routing.py:73-149, review_gate.py:120-138). The database state becomes 'triage' or 'deep_review'; if that state change is rejected it is forced, because the files have already moved and the disk is the truth (review_gate.py:158-176).

WHAT HAPPENS WHEN A STEP DOES NOT SUCCEED - THIS IS NOT THE SAME AS TRIAGE
- Segmentation raises an exception, or the pose file cannot be opened at all: state 'failed'. Nothing moves. This is treated as an infrastructure problem, deliberately kept away from human reviewers (orchestrator.py:1881-1887, and the reasoning at orchestrator.py:93).
- Segmentation runs but reports unusable boundaries: DEEP REVIEW (orchestrator.py:1892-1901).
- Reach detection or outcome detection raises: state 'failed' and the error is re-raised; the outer dispatcher logs it and marks 'failed' again (orchestrator.py:1933-1937, :1965-1969, :1514-1538).
- Reach assignment raises: a log warning, and the pipeline continues (orchestrator.py:1986). If no assignment file was written, the "touched pellet with no causal reach" check is skipped, so such a video can pass the gate as clean and be written to the database with no causal-reach attribution.
- The automatic quality check raises: a warning; the verdict stays 'auto approved' and the video proceeds (orchestrator.py:2039).
- Kinematic feature extraction raises: a warning only. The video is still marked 'processed' and will be archived - with no kinematics and nothing written to the results database (central_db) (orchestrator.py:2105-2110).
- The database write fails: a warning only (orchestrator.py:2102).
A video in state 'failed' is retried by the processing watcher after a wait, up to watcher.max_retries times, and a filed video whose re-run fails for good goes back to 'archived' (see "a filed video whose re-run fails stays filed"). A person can reset failed videos with mousereach-watch-reprocess, optionally with --all-failed (src/mousereach/watcher/cli.py:540-640).

GETTING A TRIAGED VIDEO BACK INTO THE PIPELINE
The review tool, opened on a bundle, saves the human's answers as {video}_causal_review.json inside that bundle folder (src/mousereach/review/causal_review_widget.py:880-885, :2843-2850). The {video}_triage.json file in the same folder is the automatic quality check's record and plays no part in release.

A watcher in processing-server mode calls the return scan from its scan step every tenth polling cycle - roughly every five minutes at the default 30-second poll - and returns a bounded number of bundles per queue per scan (10 whatever they take, then more while the scan has spent under two minutes since its first return, at most 50; see "the review return's budget is time, not only a count") so a deep queue does not starve actual processing (orchestrator.py:1388-1397, :1348, src/mousereach/watcher/review_return.py:222). A watcher in dlc_pc mode never calls it (its scan step, orchestrator.py:483-496, does only file discovery and DeepLabCut completion checks), so a GPU machine running with also_process true can put videos into triage but cannot take them out.

For each bundle in the triage queue the scan recomputes the picture from the bundle's own files and releases it only when there is at least one flagged segment, every flagged segment has an answer whose "reviewed" field is not false, and segmentation reads as sound OR a human's deep-review clear marker is in the bundle (the scan honors {video}_deep_review_cleared.json exactly as the gate does: such a bundle is never diverted to deep review and releases once its segments are answered -- otherwise the gate's honor and the scan's raw seg_failed divert would fight each other and a cleared video would lap the three states indefinitely). Before touching anything it makes sure the video has a row in this machine's watcher database, registering it if the review was cleared on another machine (review_return.py:134-146). It then locates the mp4 and pose file - in the bundle, then via the bundle manifest, then by searching the Analyzed archive - and refuses to return the bundle if no pose file can be found, so a cleared review is not spent on a run guaranteed to fail (review_return.py:40-95, :152-159). The data files are moved into the local Processing directory, the two bookkeeping files are deleted, the state is set to 'processing' (forced if the normal transition is rejected), and the now-empty bundle folder is removed (review_return.py:161-214).

A returned video resumes just after the step that sent it -- triage at reach assignment or at the checks, deep review at reach detection -- and every later step and check runs; see "a returned video resumes just after the step that sent it". The human's review file came back with it, so the gate sees the answers and lets it through, and feature extraction loads that same file and applies the reviewer's corrections before computing kinematics (orchestrator.py:2066-2078). Deep-review bundles come back the same way (resuming at reach detection, the person's cuts kept), but the release signal is different: either a {video}_deep_review_cleared.json marker written by the deep tools, or a {video}_unified_ground_truth.json produced by the ground-truth tool (review_return.py:108-115, :252-259).

TWO EDGES WORTH KNOWING
- The gate treats a segment as resolved if ground truth determined it, or if a review file found in any of several locations answers it. The return scan reads ground truth too, in the bundle and in the index (see "triage release reads ground truth inside the bundle"), so a video whose flagged segments include ground-truth-determined ones does not sit in the queue after the reviewer has answered everything actually asked of them.
- The server's scan step returns immediately if no DeepLabCut staging directory is configured (orchestrator.py:1364-1366), and that staging path only exists when nas_root is set. With nas_root missing, the review-return scan never runs at all.

---

## 8. Finishing a video, and reaching the database

HOW THE END OF THE PIPELINE ACTUALLY WORKS TODAY

Two names first, because the code does not use the words in the description. There is no folder called "Processed". The final destination folder is called "Analyzed" (config.py:123). Separately, "processed" is a status word the watcher stores in its own small tracking database to mean "the algorithms finished on this video"; it says nothing about where the files are (watcher/orchestrator.py:1174 and :2110).

WHICH MACHINE DOES WHAT

Each machine has a file at ~/.mousereach/config.json with a "watcher" section. Two settings decide the behaviour here (config.py:676, :678):
  - watcher.mode = "processing_server" runs the server orchestrator; anything else (default "dlc_pc") runs the GPU-machine orchestrator (watcher/cli.py:298-303).
  - watcher.also_process = true tells a GPU machine to run the analysis algorithms itself rather than handing the video to the server. Default is false.
The two roles reach the finish line by slightly different code, and the difference matters.

THE GATE - WHAT COUNTS AS SUCCESS

After segmentation, reach detection, outcome detection and reach assignment have run, the code takes a snapshot of provenance, runs a quality check, and then calls a single decision function (watcher/review_gate.py, called at watcher/orchestrator.py:2047 and :1132). It returns one of three answers:
  - deep review, if segmentation failed or the quality check raised something critical;
  - triage, if any flagged item has not been answered by a person;
  - clean, otherwise. A video whose human ground truth is fully certified (reaches and outcomes both marked exhaustive AND every pellet outcome determined -- worked out when read) is treated as clean regardless of what the algorithms flagged.
On deep review or triage the whole file bundle is physically moved out of the working folder into a review queue and the code stops there - no kinematics, no database. Only "clean" continues. That part of the description is accurate.

WHAT HAPPENS ON "CLEAN", IN THE ORDER IT ACTUALLY HAPPENS

1. Kinematic features are computed and written as {video}_features.json into the working folder the video is currently in - NOT into Analyzed (watcher/orchestrator.py:2088-2094 and :1160-1166). If a human review file exists it is found and applied at this point.
2. (No database write.) The watcher pushes nothing into a results database; a results database pulls the features file from Analyzed after filing. Only the video's state goes to the watcher's shared record, watcher_central.db.
3. The video is marked "processed" in the watcher's tracking database.
4. Later - on a subsequent pass of the watcher's work loop, as a separate job - the files are moved to Analyzed (watcher/orchestrator.py:1476-1487 on the server, :512-525 on a GPU machine).

THE MOVE TO ANALYZED

The move collects every file in the source folder whose name begins with the video id - the .mp4, the DeepLabCut pose files, all algorithm .json files, the provenance manifest, the triage file, and any ground-truth or human-review files sitting alongside - and moves them as a group (archive/core.py:146-148, :183). The destination is Analyzed/{project folder}/{cohort folder}/, worked out from the animal id in the filename by the lab's filing rules (the "filing" section of the lab settings file; see "Filing folders come from the lab settings" below): with the rule {"folder": "GrantA/PROJA", "cohort_folder": "{CODE}_{NN}"}, PROJA0304 goes to Analyzed/GrantA/PROJA/PROJA_03/. A project with no rule goes to Analyzed/<CODE>/<CODE>/ (archive/core.py filed_folder, config.py AnimalID.get_project_and_cohort). An unparseable id lands in Analyzed/UNKNOWN/UNKNOWN/.

The two roles call this differently, and it is the main practical difference between them:
  - GPU machine with watcher.also_process = true: the move is called with the readiness check switched off, so it just runs (watcher/orchestrator.py:1204-1208). Files come from the machine's local DLC_Queue folder, and leftovers there are deleted afterwards.
  - Processing server: the move is called with the readiness check switched ON (watcher/orchestrator.py:2133). That check (archive/core.check_archive_ready) reads each stage's validation_status out of the stage output files themselves and accepts validated or auto_approved; it no longer asks the pipeline index cache. When the check fails, the move is logged as failed-will-retry and is not treated as an error (watcher/orchestrator.py:2160-2165) - so the video stays in the local working folder until the check passes.

If the move does succeed, the watcher marks the video "archived", copies its processing log into a shared audit database on the network drive called watcher_central.db (a provenance log, a different file from the results database (central_db) - watcher/db.py:1200-1220), releases its multi-machine claim, and deletes the staged copies from the network staging folder.

HOW THE DATABASE WRITE WORKS

For each video the syncer flattens the features file into one row per reach and then, in a single transaction, deletes every existing row for that video name and inserts the new ones (sync/database.py:613-631). Nothing is archived first. There is no history table, no archive table, and no database trigger preserving the old rows (sync/database.py:372-410). A flat CSV dump of the whole table is rewritten in place afterwards (sync/database.py:746-795). So a reprocessed video's earlier numbers are simply gone.

The database push is deliberately silent about failure. It returns false and does nothing at all if the file is not a features file, if the animal id cannot be parsed, if the database is unreachable, or if the animal is not already listed as a known subject in the database; it never raises (sync/database.py:796-841). The server logs that as a debug-level "skipped" line. A video can therefore complete successfully with zero rows written and no visible complaint.

Two more things worth knowing. Easy and Flat videos are not segmented and get a session file instead of per-pellet kinematics (_make_features), then are filed. The watcher writes each video's state into its own shared record, watcher_central.db (GPU nodes: pipeline_videos), not into the results database (central_db).

THE ONE PATH THAT DOES MATCH THE DESCRIPTION

A separate tool, the "bring current" routine (`reprocess_video_to_current` in pipeline/reprocess_to_current.py, run from Python by hand), re-runs an old filed video on the current algorithm versions with the watcher's rules (listed in the section "bring-current keeps the watcher's rules" further down): it compares the video with its hand scores, checks the same gate, and sends a held video to its review queue through the watcher's own router. A clean video is filed only with its features file, through archive/core.archive_video (the finalize step, after the gate, in reprocess_video_to_current): the new files are staged, a verified copy of each file they replace is kept in a version-stamped Archive tree, the new files are renamed into place with the features file last, and only then are the older leftover files swept. A failed move is an error, never a success (see "bring-current files all or nothing, and its holds are visible" below). Bring-current pushes NOTHING to any database: the database tool pulls filed results from Analyzed itself. That file-level archiver never archives the video itself or the human ground-truth and human-review files, which stay with the video permanently (archive/supersede.py). The watcher's own filing step calls the same archiver.

BACKUPS

A periodic job copies the configured folders (backup.sync_dirs, or the built-in default list) from the source root to a backup location using robocopy in add-only mode - newer files are copied over, deleted files are left in place on the backup; claim folders, liveness reports, half-written files and SQLite rollback journals are never copied (see the update below on what the backup leaves out) (watcher/backup.py, `DEFAULT_SYNC_DIRS` and `_sync_dir`). That preserves a copy of the results database (central_db) file, but it is a whole-file disk backup on a timer, not a record of which rows a given sync replaced.

---

---

## cuts a person made or confirmed are a person's everywhere

Every place that decides "these cuts are a person's" asks one function, `review/causal_review_io.py: cuts_taken_as_made`: `boundary_source: "human"` (the fixer's mark) OR `cuts_confirmed` (a person's word that the cuts stand as they are). It is asked by the resume rules (`watcher/resume_point.py`: a person's cuts are exempt from the segmenter's version, so later outputs are not discarded merely because the segmenter version is old), the version scan and recording retirement (`reprocessor._drop_human_seg_staleness`, `collage_provenance._drop_human_seg_staleness`, `reprocessor._segments_human_fixed`), a failed run that holds a person's unfiled cuts (`orchestrator._unfiled_cuts_of_a_person`), the release check (`release_cli`), the triage view (`triage_status`), the segmentation step, the stager, the length and count checks and the review matching. What it deliberately does not cover: the re-cut records of the fixer's own saves (`cuts_set_at`, `cuts_replaced`, `resegmented.py`, `hand_cuts.py`), which read fields only the fixer writes.

## an existing output is kept when its version is at least the step's number

Whether a step's existing output is kept (a review return, a restored hold, the resume point of a run, the version scan's view of an unfiled video, the manifest
comparison every scan, the reconcile report, the version index and the dashboard read) is decided by one function, `pipeline/versions.py: version_acceptable`: ONE
number per step. An output whose version is at least that number is kept; an older one, or one with no readable version, is redone. It is not compared with the
declared current version, so code newer than the declaration file knows is always accepted and a forgotten declaration re-runs nothing. There is no list of versions to
reject.

The number is `minimum_versions` beside `versions` in `pipeline_versions.json` (`{"segmenter": "2.2.3"}`). Where a step has none it is a fixed number in the code
(`DEFAULT_MINIMUM_VERSIONS`: segmenter 2.2.3, reach detector 8.1.0, outcome detector 6.1.0, assignment 2.1.0 -- the oldest version the earlier rules accepted),
lowered by any older version the declaration lists under `compatible_versions` for the step. It does not rise when the declared current version is bumped: older outputs
are redone only after `minimum_versions` is edited. A step the declaration names no version for is held to its number all the same, and an output with no readable
version is older than it. Versions compare as versions (3.0.0 > 2.2.10 > 2.2.4); a suffix such as "-dev" or "-trial" counts by its numeric part; "9" and "2.2.4garbage"
are not versions. The kinematic extractor is not one of these steps: its output is recalculated, never reused, and `compare_manifest_to_current` keeps its exact
comparison with the declared extractor version (a filed video's kinematics are recalculated when it moves). A person's cuts (made or confirmed) are exempt from the
segmenter's number. A filed video stays final: nothing here re-runs it. Every other place that reads the manifest comparison (`reprocessor` scan and two-way door,
`reconcile`, `version_index.status_maps`, `dashboard/version_currency`, `collage_provenance`, `reprocess_to_current` skip-if-current) gets the same answer; a
failed filed re-run's fingerprint (`reprocessor.failed_rerun_stamp`) includes `minimum_versions`, so raising a number makes the scan offer it again.

## the tray-chain segmenter is the tool's segmenter; a video it leaves to a person goes to re-segmentation whole

The segmentation step (`segmentation/core/batch.py: process_single`) asks `segmentation/core/engine.py: run_segmenter`. The tray-chain segmenter (3.0.0, the version the tool declares) cuts every video the pipeline processes, by the watcher or by hand, with no marker and no setting; its segments file and manifest name it (version 3.0.0, `segmenter_algorithm` `tray_chain_<chain version>`; files written while it ran on ordered re-runs only also carry `segmenter_trial: true` and are read as its cuts, `engine.is_tray_chain_cut`). The previous segmenter (multi-proposer, 2.2.4) is kept in the code and cuts only where the setting `segmentation.algorithm: "multi"` or the environment variable `MOUSEREACH_SEGMENTER=multi` names it; a video a person ordered re-run from segmentation (the marker `<video>_rerun_from_segmentation.json` beside it, `batch.algorithm_for`) is cut by the tray-chain segmenter whatever the setting says. A video already segmented -- in a queue, held for hand scores, or filed -- is not re-cut by a review return, a restored hold or the version scan, whichever segmenter cut it (the segmenter's floor is still 2.2.3). A re-run video keeps the cuts of its run for the rest of it: the marker stays beside it in Processing until the run has ended (filed, or back in a review queue), and the step keeps cuts that are already written on a retry, a restart or a restored hold (`batch._kept_trial_cuts`); the marker is never carried into a queue's bundle or the filed folder. What follows in this paragraph is the tray-chain segmenter's path: the WHOLE-video hand-over exists only there. The result tells the caller which of two things happened as a fact, not as error text: `error_kind: "infrastructure"` (the step broke: the watcher marks it failed and its retry runs it again, never a queue entry) or `error_kind: "to_a_person"` (the segmenter ran and left a boundary to a person, or the tray had fewer presentations than a full tray: the WHOLE video goes to deep review with the cuts it placed in its bundle, `orchestrator.segmentation_could_not_run`). Both of the watcher's pipelines (`_run_pipeline` on the processing machine, `_run_local_pipeline` on a GPU node set to analyse) and the by-hand run take this one path.

The pellet outcome algorithm and the causal reach assignment algorithm each end with added steps (`mousereach/added_steps`; outcome version 6.2.0, assignment version 2.2.0): a frozen chain of checks that decides pellets the earlier steps of the two algorithms send to a person. They run in normal processing after reach assignment and before the processing manifest, the quality check, the hand-score check and the review gate (`orchestrator._added_steps`), once per outcomes file (the file records the turn in `added_steps_run`; a pass that reuses the file does not call the chain again), and only when the tool's own rule calls a pellet open (`review/triage_status.py`). The chain is not part of the package: it is a frozen folder of scripts and models named in the lab settings (section `added_steps`: `chain_dir`, `hash_file`, `extra_hash_files`, `python`, `score_python`, `run_root`, `score_options`, `reads_elsewhere_lists`, `time_limit_s`, `keep_run_folder`, and the switch `run_in_normal_processing`, on unless set to false), called by path on a copy of the video's files; every file of its hash list and of the further hash lists is verified before each run (`added_steps/runner.py`). For each open pellet the chain decides (outcome, causal reach, deciding steps) or leaves it with a person. A decision is written as the two algorithms' output (`added_steps/apply.py`): the segment's outcome in `_pellet_outcomes.json` (no longer `triaged` or flagged, `stage` = `added_steps:<steps>`, with an `added_steps` block naming the pellet outcome algorithm's steps that decided the outcome, the causal reach assignment algorithm's steps that named the reach, the reach, and what the segment said before) and the causal reach in `_reach_assignments.json`; the replaced files are kept under `_archived/outcomes_before_added_steps_<time>`. They never write a review record; a pellet a person answered is not open and is never written; a pellet left with a person keeps its records. When the steps cannot run (not set up on the machine, the drive missing, a hash that differs, a stage that fails, a video the chain would read from another place) nothing is written, the reason is logged as the `added_steps` step, and the video goes on to the checks as it would without them; they are tried again at its next pass. When a video returns from triage, reach assignment runs again and the reaches the steps named are put back from the outcomes file (`apply.reapply_reaches`). Raising the two versions re-runs no filed video and raises no floor (`minimum_versions`), so videos waiting in a queue keep their outputs. A video already waiting in triage does not pass the steps by itself: `mousereach-rerun-from-segmentation --added-steps` takes it back with the run marker `<video>_run_added_steps.json` (a run marker like the segmentation one, `pipeline/fsutil.py`; it also makes the steps run when the switch is off). The take-back reads the bundle's segments file (`rerun_from_segmentation.entry_and_why`): a video the tray-chain (version 3) segmenter already cut, or whose boundaries a person set or confirmed (`boundary_source: human`, `cuts_confirmed`), resumes at the checks, so its cuts, reaches, outcomes and assignments are kept and only the added steps, the checks and the gate run (it is never re-cut: a person's boundaries are the best there are); for that entry neither "a person's work in its files" nor an open "are you sure?" refuses it (a review-window claim, an unreadable review copy, a watcher at work on it and a crystallized video still do), a person's answers and marks stay as they are, and the steps never decide a pellet a person marked or on which an "are you sure?" is still open (`apply.open_recheck_segments`: left as not sure); any other video is re-run from segmentation first. `--preview` says which entry and why. With `--calls-from <folder>` a video that is not cut again gets the calls a bulk run of the chain already stored (`added_steps/precomputed.py`) instead of a chain run, when they belong to its present files: its pellets are the stored pellets, every open pellet has a stored call, each stored reach is one of the pellet's reaches, and no input file changed after the stored run scored the video; otherwise the chain is run. The outcomes file records which (`added_steps_run.calls`).

`mousereach-rerun-from-segmentation` (`watcher/rerun_from_segmentation.py`) takes chosen triage videos back with `review_return._return_to_processing(..., resume_from="segmentation")` and runs them with `run_one.run_one_video`, or leaves them for a running watcher (the row says `processing`, `resume_stage` `segmentation`). It refuses a crystallized video, a video the watcher is working on, a bundle another process moves, a bundle open in a review window, and (without `--added-steps`, or with it for a video that is to be cut again) a video whose review holds an open "are you sure?" recheck (one whose frames no answer given since covers; the refusal names the frames to answer in the review window) or a copy that cannot be read (in either queue: its answers could not be put back, and the next save would rewrite the durable copy without them). A video in the re-segmentation queue is refused too, unless the person adds `--from-resegmentation` and names it: then it is taken from that queue when its routing reason is one a new cut answers (the triage window's "Escalate: bad segmentation", `segmentation_failed`, cuts too close to answer a pellet) and no person set or confirmed its boundaries there and nobody is at work on it (`rerun_from_segmentation.resegmentation_refusal`: no person's file, every review copy readable, no claim, no change in the last 30 minutes by the file server's clock, no triage folder beside it, not cut by the tray-chain segmenter already; a person's answers, "uncertain" calls, notes and corrections in any review copy do NOT refuse it, in either queue: they are tied to frames, not to boundaries, and are put back by frame after the new cuts, an answer that cannot be placed sending its pellet to triage with the earlier answer shown; the command records the re-run at take-back, `answers_follow_frames_since` in its segments file and in every copy of its review file, kept by every writer of either, so every later re-cut of it -- a person's in the segmentation fixer included -- also follows the answers and notes by their frames), asked again under the video's review claim, which the command holds until the move is done so no review window picks the video meanwhile. A triage video that also has a re-segmentation bundle is refused with or without the flag (deep review supersedes triage). The queue's routing record is dropped when a video leaves a queue, so its reason is first copied into `<video>_reason_before_rerun_<time>.json` (`review_routing.KEPT_REASON_INFIX`); being no input and no machine output, that file is a person's file to every mover and goes with the video to the next queue or the filed folder, and the triage and re-segmentation windows show it (`review_routing.kept_reasons_text`).

## Segmentation now says when it forced the answer

The segmenter emits exactly 21 boundaries every time. That count is hard-coded
and guaranteed by a safety net, so a forced segmentation and a measured one
looked identical downstream, and the count was never evidence that anything
worked. (Since 2.2.4 the boundaries are also guaranteed strictly increasing:
duplicates -- which became zero-length segments and self-generated triage work
-- are deduped and re-projected, recorded in `anomalies` and `needs_human`.) Reviewers hit the consequence directly: the algorithm's outcomes were
right and the segment NUMBERING was wrong, drifting by one and then two through a
single video, which made bench pellet 7 get compared against footage of pellet 8.

Three changes:

- `segment_video_multi` now keeps every candidate timepoint it considered, used
  or not, in a `candidates` list in `{video}_segments.json` -- frame, which of
  the four tray corners proposed it, how strongly they agreed, and whether it
  became a boundary. They are kept so that when the chosen
  boundaries are wrong the alternatives can be seen.
- It also writes `needs_human`: its own account of why the boundaries want
  checking. It is non-empty when boundaries were invented at the median cadence
  to reach 21, when real detections were discarded to fit that count, when
  boundaries were interpolated or fell back rather than being detected, when
  reference tracking was not `good`, or when three or more detected candidates
  went unused. Empty means the boundaries were found rather than forced.
- `needs_human` is RECORDED ONLY. Nothing routes on it. It was briefly wired
  into the review gate and was switched off the same day: the rule fired on
  a sizeable share of ordinary videos, and checked against videos a human had
  actually judged mis-segmented it caught few of them. Most of those had textbook
  segmentation output, because they were offset rather than malformed, and
  nothing measurable inside a single video can see that. It never routed a
  video before being disabled. The established route remains a person noticing
  during review and pressing "Flag Session", which works.

`mousereach-fix-segmentation` is the tool for that queue. It does segmentation
and nothing else: it lists the candidate timepoints, lets you take or drop cuts
and add one at the current frame, shows the segment lengths so a missing cut is
visible as an over-long segment, and on save archives the original, records the
algorithm's cuts alongside the corrected ones, stamps who corrected it, and
clears `needs_human` so the video moves on.

---

## every watcher command reads the same database

The daemon honoured the node's `db_path` config override; the seven other
commands -- status, reprocess, quarantine, process-animal, version-check,
crystallize, uncrystallize -- hardcoded the fallback and could silently read a
stale database. Crystallize, the brake that protects published videos from
reprocessing, would then have found no videos and protected nothing. All eight
sites now resolve through one helper that loads the node config and prints the
path it chose, so a wrong database is loud.


---

## a row never claims a file the machine does not have

Three failures on a GPU node, one cause.

The staging step crashed with `TypeError: expected str, bytes or os.PathLike
object, not NoneType`. Videos sat in the node's database with no
`current_path` and no `dlc_output_path`, churning. Collages could not enter the
pipeline at all.

All three came from cross-node recovery. On startup a node reads
`pipeline_videos` and `pipeline_collages` out of the results database (central_db) and copies the
states it finds into its own database. Those tables carry state and no usable
file path -- every row in `pipeline_videos` had
`source_path` NULL, because `sync_video_state` was an `INSERT OR REPLACE`, which
is a DELETE plus an INSERT: every column the caller did not name was reset to
NULL, and callers name a state and a timestamp, never a path. Recovery
substituted the string `'recovered'`, adopted the remote state anyway, and the
node ended up with videos in `dlc_complete` that it had never held. The work
loop picked one up every cycle and `Path(None)` raised. For collages the
substitute was the owning HOSTNAME, which `_process_collage` passed to
`Path().exists()`; that always failed, and because the row existed, the intake
scan skipped the file forever -- the collage was locked out with the .mkv
sitting in the intake folder.

What changed:

- `sync_video_state` is an UPSERT. It updates the columns it is given and
  leaves the rest alone, so a path written once survives later state syncs.
- `watcher/locate.py` is the one place that answers "is this claimed path a real
  file, and if not, is the file anywhere on this node?". It holds
  `resolve_pose_input` (moved from orchestrator.py) plus `locate_video_file` and
  `locate_pose_file`. Everything there returns a real file or None -- never a
  placeholder, never a directory. Handlers that MOVE what they find, or write
  beside it, pass `search_archive=False`, so a hit in the archive can never make
  the stager empty the archive or DLC drop a pose file into it.
- Recovery adopts an in-flight state only if this node actually has the file.
  Otherwise the row is recorded `unresolvable` with the owning host and its state
  in `error_message`. A collage this node cannot see is not registered at all,
  so the intake scan can register it properly the moment it can.
- `unresolvable` is a new terminal video state. It is deliberately not `failed`:
  `failed` is a retry state, and it reads to people as "something went wrong with
  this animal's data". Nothing went wrong -- the file is on another machine. The
  work loop never selects it, `error_count` is not incremented, and
  `_recover_local_dlc_queue` puts the video straight back into the pipeline if
  its file ever appears on this node.
- `register_video` no longer requires a source path. Given none, it looks for the
  video on this node; found, the real path is recorded, and not found, the row is
  created `unresolvable`. The `NOT NULL constraint failed: videos.source_path`
  error cannot happen from any caller.
- `discover_new_collages` repairs a collage row whose recorded path is not a
  file, which unblocks the collages already poisoned by the old behaviour.
- `mousereach-watch-unresolvable` lists, sweeps and retries. `--sweep` moves
  existing pathless rows out of the work loop; nothing is deleted.
- `mousereach-watch-unresolvable --decide <id> --reason <text>` records a
  person's word that a row is settled for good (a name typo for a video filed
  under its right name, an empty camera position, a duplicate). The row stays
  `unresolvable`; its reason gets the fixed start `decided, nothing to do`
  (`stopped.DECIDED_REASON`), followed by the sentence, who, when and the
  earlier reason. Every screen reads that start through `stopped.is_decided`
  and shows the row as decided instead of stopped: the status command, the
  dashboard (stage "Decided: nothing to do", not in the "Stopped: needs a
  person" tab), the health lines and the node's stopped counts. No scan
  matches that start, so a decided row is never brought back; `--undecide`
  restores the earlier reason. **Why a start of the reason and not a new
  state:** every other meaning of an unresolvable row is recorded that way
  (posed files on their way, waiting in the shared singles folder), so no
  transition, handler or database column had to change. The same command
  takes a recording's file name for a `failed` recording row with no file
  behind it (left by a rename): the marker goes into the row's error text, the
  status command counts it as "Decided, no such recording" and the retry list
  omits it (`stopped.undecided_failed_recordings`).
- `mousereach-watch-unresolvable --forget-recordings <file of names>` deletes the
  rows and claims of named recordings and of the videos cut from them, so a
  replaced recording file is taken up as new (`--dry-run`, `--local-only`; no
  file of video or results is touched; `watcher/forget.py`). The dashboard's
  "Redo a recording..." (`dashboard/redo_recording.py`) calls the same
  `forget_by_name`, shows the dry-run lines and asks. It also holds the
  one-watcher lock while working (refused when a watcher has it) and deletes
  nothing when the counts differ from the previewed ones; the command does
  neither.
- `mousereach-watch-unresolvable --recut <recording file>` sends a recording
  to the cut step again for its unresolvable children
  (`stopped.recut_recording`). The cut step skips a child whose row is past
  `discovered`/`validated`/`failed`, so children parked while their tray type
  was not processed were never cut again. The command sets each such child to
  `discovered` and the recording to `stable`, on the machine that holds the
  recording's shared claim; children that are filed, held for review, decided
  or held by a machine are left alone. **Why `discovered` and not
  `validated`:** the work loop fetches every `validated` row from the shared
  singles folder, finds no file and parks it again before the recording is
  cut; no loop works a `discovered` row.

Separately, the DLC-staleness rule was too blunt. A manifest naming an older
scorer set scope 'full', which meant "put it back on a GPU". Most such videos
can already have the declared pose sitting in the archive (for example in a
`DLC Model <generation>/` tree from a bulk pose job); re-posing them would spend
GPU-hours regenerating files that exist. The scanner now
indexes the archive's pose files once per scan and downgrades those videos to
scope 'segmentation' -- every post-DLC stage re-runs against the pose already
there. Videos with no current pose keep scope 'full'. Their manifests are not
edited: the manifest correctly records what produced the current results, and the
reprocess run rewrites it with the pose that actually ran.


---

## which watcher database is authoritative, and one that is not

A check of whether a large set of videos still needed a new pose found that
they did not. Their manifests recorded the declared scorer and the current version
of every tracked stage, and the processing node's own live database held no
'outdated' rows at all. The check took far longer than it should have, because
two separate places make a stale or empty database read like live state. Neither
is described anywhere else, so both are recorded here.

THE PER-HOST FILE UNDER watcher_state IS A BACKUP, NOT STATE

`nas_root/watcher_state/<hostname>/watcher.db` is written by `backup_db`
(watcher/coordination.py:175) as a plain `shutil.copy2` of that node's local
database, through a `.tmp` file and a rename. Exactly one caller reads it --
`restore_db` (:208) -- and only when the local database is missing or smaller
than 4 KB, which means a fresh or wiped node. Nothing else in `src/` or `tests/`
refers to `watcher_state` at all.

So it is a restore safety net with no defined freshness. `_backup_local_db`
(watcher/orchestrator.py:801) runs opportunistically inside the work loop
(:1262), not on a timer, so the file's timestamp records when that node last
completed a cycle -- not when its contents were true.

Reading it as pipeline state is a mistake, and an expensive one. A GPU node's
backup can hold many videos in 'outdated' (many at scope 'full', which reads as
"needs a new pose each") while the processing node's live database holds zero
outdated rows, and the manifests for those same videos record the declared
scorer and current versions throughout.

The authoritative database for a node is the one that node's own watcher writes:
the `db_path` override in its `~/.mousereach/config.json`, else
`processing_root/watcher.db`. For reprocessing questions the processing node's
copy is the one that decides, because it is the only role with
`reprocesses_partial` true (orchestrator.py:433; the GPU role sets it false at
:728 and therefore passes `full_only=True`, marking only the scope it can
drain). Note that `handles_reprocessing` does NOT distinguish the roles -- the
GPU role sets it from `also_process` (:756), which is true on any GPU node that
also processes.

A gap worth recording: such a backup has also been seen holding rows at scope
'kinematics', which `full_only=True` should have prevented that node from
marking. Whether they predate the flag or arrive by another path is not
established here.

THE DASHBOARD STILL HARDCODES THE PATH THE CLI STOPPED HARDCODING

All eight watcher commands resolve their database through `_resolve_db_path`, which honours the node's `db_path` override and prints the path it chose so a wrong database is loud. The dashboard does not. It
resolves correctly in one place (dashboard/widget.py:892) and hardcodes the
fallback in four others: :365, :593, :1284 and :1415.

On a node whose override points at, for example,
`processing_root/watcher_local.db`, the hardcoded `processing_root/watcher.db`
sitting beside it can carry the full schema and zero rows. The GUI then opens an
empty database while the watcher writes a full one -- the same failure the CLI had, silent, and indistinguishable on screen
from "there is nothing to do".


---

## `mousereach-reconcile` checks videos against "done", from files only

A new read-only command (watcher/reconcile.py) is the first step of
DESIGN_FILESYSTEM_AS_STATE.md. It judges every single-animal video on the share
against the definition of done -- analysis current or declared compatible, with
every saved human review reflected, AND sitting beside the video in
`Analyzed/<project>/<cohort>/` as `archive/core.get_archive_destination` works it
out from the name -- and lists each mismatch per video. Exit 0 means none, 1
means some, 2 means it could not judge (no share configured, or no
`pipeline_versions.json`).

WHAT IT READS, AND WHAT IT DOES NOT

Folders only: the review queues (`bundles_in`, date-named directories only),
each queue's build folder `<queue>/.incoming/` (see the routing update below),
Failed, Quarantine, the two folders a single waits in, read from `Paths` when the
check runs (`Unanalyzed/Single_Animal`, `Processing/Posed`), every leftovers folder
at `Processing/_leftovers_pending_cleanup_*/*`, and one
pruned walk of `Analyzed` that skips `DLC Model*`, `Multi-Animal`, `Archive`,
`Folder Template`, `UNKNOWN` and anything starting with `.` or `_`. It never opens
a watcher database, so a stale or empty database cannot mislead it, and it writes
nothing.

Currency is not re-implemented. It calls the version scanner's own rules
(`compare_manifest_to_current`, `ReprocessingScanner._drop_human_seg_staleness`,
`ReprocessingScanner._pending_review_path`), so the check and the watcher cannot
disagree about what "current" means.

WHAT COUNTS AS A MISMATCH

  * not_current -- analysis in the right place but outdated, missing a recorded
    version, or missing a saved human review.
  * wrong_place -- analysis in a different folder than the name says, a second
    copy elsewhere, or a current analysis with no video beside it.
  * stray_review_bundle -- already done, but a bundle still sits in a queue.

Not mismatches: held in a review queue, in Failed or Quarantine, waiting in a
pre-analysis folder, or an unsupported tray. A copy in a leftovers folder (set
aside when the folder layout changed) of a video that exists elsewhere is a
leftover pending cleanup; a video whose ONLY copy is there is listed per video,
because it may be real work.

Collages are not judged yet.


---

## no walk of Analyzed reads superseded outputs

Superseded outputs keep their original names (`{stem}_features.json`,
`{stem}_processing_manifest.json`, `{stem}DLC_...h5`), so a plain `rglob` over
Analyzed cannot tell an older generation from the live one. Every consequence
was silent: the version scan could read a superseded manifest and mark a
current video outdated, a returning review bundle could be re-run on an
old-model pose, `mousereach-route-to-queue` could write flags into an archived
file and move an archive folder into a review queue, and the cohort reach
export could gain rows from old generations.

Every walk of the Analyzed tree now goes through `pipeline/analyzed_tree.py`
(`iter_files`, `first_file`, `is_superseded_dir`) and never enters a folder
named `Archive` (the superseded-output root) or `_archived` (MouseReach's own
pre-modification backups, e.g. from the manifest backfill CLI).

`DLC Model <N>/` folders are deliberately still walked. They are live pose
storage: a finished video's current pose can sit only there, and the version
scan and the pose lookups depend on finding it.

WHAT WAS SWITCHED

The version scanner (pose index, manifest and features index, the per-video
fallbacks, the mislabel divert to deep review), the reprocess pose lookup in
the orchestrator, the review-return fallback lookups, `mousereach-route-to-queue`,
the dashboard's folder scan and manifest index, the census walk, collage
provenance, the manifest backfill CLIs, the field audit, the cohort reach
export, reprocess-to-current, the fix-segmentation video lookup, and the ASPA
feed, importer and sync cohort listings. `mousereach-reconcile` shares the same
constant. Depth-limited globs such as `*/*/name` are filtered as well, because
`Analyzed/Archive/<folder>/<file>` is exactly two levels deep.

An unlistable folder behaves as it did under `rglob`: a PermissionError is
skipped, anything else (a network error, for instance) raises. `os.walk`'s
default would have skipped it silently and returned a partial answer that
looked complete.

The manifest backfill CLIs now put their backup copies under
`<NAS_ROOT>/_archived` whatever `--root` is; with `--root Analyzed/<project>`
the old default put them inside Analyzed.

The archive root itself moved under Analyzed in the stage-folder change below;
contract tests in `tests/test_analyzed_tree.py` tie the skipped name to
`archive.supersede.default_archive_root`.


---

## stage folders -- the folder a video is in says where it is

The shared folder now follows DESIGN_FILESYSTEM_AS_STATE.md. Three stage folders
were renamed, and the superseded-output archive moved under the finished tree:

    Unanalyzed/Single_Animal/       was Processing/Single_Animal             (Paths.SINGLE_ANIMAL_OUTPUT)
    Processing/Posed/               was Processing/DLC_Complete              (Paths.DLC_STAGING)
    Processing/Review/deep_review/  was Processing/Review/flagged_for_review (Paths.DEEP_REVIEW)
    Analyzed/Archive/               was the top-level Archive/ for superseded outputs
                                    (archive.supersede.default_archive_root)

WHY: a folder names a place work rests and what it is waiting for. A cut single
is waiting for a pose, not being worked; a posed video waits for the algorithms;
the deep-review queue sits beside triage under the name of what it is. A
top-level Archive/ beside Unanalyzed/ and Processing/ read like a stage.

`pipeline/pipe_structure.TARGET_DIRS` builds exactly this skeleton and never
creates a retired name; `tests/test_stage_layout.py` holds it and `config.Paths`
together. `pipeline/pipe_migrate.py` is gone: once the paths were repointed its
map would have moved live waiting work back into the retired folders.

GUARD FILES

On a migrated share a plain FILE sits at each retired folder name. Old code that
tries to create or list one raises (FileExistsError, NotADirectoryError) instead
of silently rebuilding the folder and working where nothing looks. Listings that
may meet one read it as empty (`census.runner.ids_in_dir` and `bundles_in` use
`is_dir()`). The copies left in the old folders were set aside under
`Processing/_leftovers_pending_cleanup_<date>/` until cleanup;
`mousereach-reconcile` reads them as leftovers, never as a stage.

AN UNMIGRATED SHARE IS NOT SILENT

Where a retired name is still a real FOLDER (a share that was never migrated),
`mousereach-watch` refuses to start, `ensure_pipe_structure` reports it under
`failed`, and `mousereach-reconcile` prints a warning before anything else and
exits 1. All three check by stat only and never list the folder.

REVIEW BUNDLES

Bundle manifests store absolute paths, which go stale when a folder above the
bundle is renamed. The review tool resolves the video and pose through
`review/bundle_media.py`: the manifest path when it is a file, else the bundle's
own copy. A new manifest never points at pose staging: when the only pose found
is the staged one, `review_gate._write_review_manifest` copies it into the bundle.

A top-level `Archive/` may still hold `historical/` (read-only source material,
the ASPA collage importer's default source).


---

## routing into a review queue -- built out of sight, returned with its provenance

The first real run of `mousereach-route-to-queue --worklist` (an integrator's
bench-vs-pipeline disagreement scan, which moves videos from Analyzed into a
queue) exposed three defects. What changed, and why:

A QUEUE BUNDLE APPEARS IN ONE RENAME

`review_routing.move_video_bundle` builds a NEW bundle in
`<queue>/.incoming/<stem>/` and publishes it as `<queue>/<stem>/` with one
directory rename. WHY: creating the empty `<queue>/<stem>/` first and moving the files in one at a time would let the running watcher's return scan see the empty folder, retire it to `_Problematic` mid-route and fail every remaining move with "No such file or directory", because a move onto the share is a copy that takes seconds per file. A partly filled folder could also be judged as a
bundle (`triage_status`) before all its files had arrived.

WHY a dot-folder under the queue root: the queue readers that judge, retire or
release bundles (`review_return._bundles`, census `bundles_in` and
`review_completeness`, dashboard `folder_scan`, `release_cli`,
`reconcile`) skip names starting with ".", so a bundle being filled is neither
an empty folder to retire nor a bundle to judge; and staying under the queue
root keeps the rename on one volume, where a directory rename is a single step.
Other readers of the queue roots (`collage_provenance`, `reprocess_to_current`'s
skip list, two review widgets) do not filter dot-folders; they key on
stem-named files or folder names, so `.incoming` matches no video there by
accident, not by rule. A new reader must add the filter.

Only `move_video_bundle` builds out of sight. The
bring-current path (`reprocess_to_current._stage_review_bundle`) goes through
`review_gate.route_to_queue` too, so it builds out of sight as well (before, it
created `<queue>/<stem>/` first and filled it file by file).

  * A bundle that already exists (a re-route, or a divert into an existing
    bundle) is already visible, so files move straight into it as before.
  * If the rename fails (normally because the same stem's bundle appeared
    meanwhile), the built files are moved in one by one -- same-volume, so
    milliseconds -- rather than left in the hidden folder where no queue reader
    would ever see them.
  * Two routes of the same video share `<queue>/.incoming/<stem>/`. If one
    publishes it while the other is still filling it, the other moves its
    remaining files, and writes its routing manifest, into the published
    bundle. WHY: otherwise its moves would fail and its manifest write would raise out of the route, losing its record and leaving files in their source.
  * Once files have moved, the publish is always attempted, even when writing
    the routing manifest into the build folder fails; the manifest is then
    written into the published bundle (with the retrying JSON writer,
    `fsutil.dump_json_with_retry`). WHY: otherwise that exception would skip the publish and strand every file -- the video's only copy -- in the hidden folder, while the caller marked the video failed with nothing left in Processing to retry.
  * A file that could not be moved in the fallback stays in
    `<queue>/.incoming/<stem>/` beside the published bundle (never deleted),
    and `review_return._return_to_processing` refuses to return that bundle,
    naming the folder, while the build folder holds files. WHY: the file most
    likely to be stuck is a locked mp4; later routes write straight into the
    visible bundle and never read staging, so returning would re-run the video
    without it. `mousereach-reconcile` adds a note naming the leftover to that
    video's queue verdict.
  * The routing manifest `<stem>_routing.json` records `failed_files` beside
    `moved_files`: each file that could not be moved, with its error. WHY: a part-moved bundle would otherwise be a log warning only, invisible in the record the
    review tool and audits read.
  * A route that dies partway leaves its files in `<queue>/.incoming/<stem>/`,
    and the next route of that video reuses them. `mousereach-reconcile` lists
    such a video as `held_for_person`, found in `incoming:<queue>`, with "being
    routed into <queue>, or an interrupted route -- check if this persists". A
    route takes seconds, so the same video there on a later run means a route
    died.

AN EMPTY QUEUE FOLDER IS LEFT ALONE FOR 30 MINUTES

The return scan still removes an empty triage folder (residue of an earlier
divert or return; earlier versions filed it away to `_Problematic`), but
only once the folder's
modification time is 30 minutes old (`review_return.EMPTY_DIR_GRACE_SECONDS`).
WHY: "empty" is not "abandoned". A router may have just created the folder and
still be moving files in (a bundle that already exists, and a failed rename, are
filled in place), and the share stamps that time with its own clock, which can
differ from the scanning node's by many minutes. So age is judged
conservatively: a time in the future counts as young, and so does a folder whose
time cannot be read. Real residue just waits for a later scan; an empty folder
holds no work. The deep-review loop never retires empty folders (an empty folder
has no clear marker, so it is never acted on).

The same scan names, in a warning once per watcher run, any
`<queue>/.incoming/<stem>/` older than 30 minutes: "being routed or an
interrupted route; a person should check". It never moves or deletes one. WHY:
those files are the video's only copy (it has already left where it came from),
and whether a route is still running or died half-way is for a person to judge.

RETURNING A CLEARED BUNDLE KEEPS ITS PROVENANCE AND ITS CHOSEN POSE

`review_return._return_to_processing`:

  * Queue-only metadata is matched by exact name (`<stem>_manifest.json`,
    `<stem>_routing.json`, `manifest.json`). WHY: the old suffix match on
    `_manifest.json` also caught `<stem>_processing_manifest.json`, the video's
    provenance record, and deleted it from every returned bundle. Stage reuse
    is decided from the stage outputs, never from this file, and a normal re-run
    regenerates it before the review gate. When that regeneration FAILS, the
    pipeline now moves the old manifest into `<processing dir>/_stale_manifests/`
    (`_set_aside_stale_manifest`, logged as an ERROR) instead of leaving it to
    be stamped by kinematics and archived as this run's provenance. WHY: a
    stale manifest makes reconcile read the video as current; with none, the
    video reads as not current and a person sees it. Still open: a real
    segmentation failure is routed to deep review before the manifest is
    regenerated, so that re-routed bundle carries the previous run's manifest.
  * The pose recorded for the re-run is the one `_resolve_inputs` selected
    (`select_pose_file`). WHY: whichever `.h5` the move loop moved last could be the wrong, often older, one in a bundle holding two pose generations.
  * Gate-routed bundles are self-contained (the mp4 and pose move in with the
    algorithm outputs); only legacy staged bundles point at an mp4 and pose left
    in Analyzed. The docstring had said the opposite.

MOUSEREACH-ROUTE-TO-QUEUE WRITES THE WATCHER'S OWN DATABASE, OR NOTHING

`route_cli.main` opened a bare `WatcherDB()`, which defaults to
`<processing_root>/watcher.db` and ignores the node's `db_path` override. Every
state write went to an unused decoy database while the bundles moved on disk
("Disk and DB now disagree"). It now resolves the database the way the daemon
does (`db_location.resolve_watcher_db_path`: the configured `db_path`, else
`<processing_root>/watcher.db`), prints `[watcher db] <path>` (to stderr with
`--json`), and REFUSES to route -- exit 1, nothing flagged, nothing moved --
when that file does not exist or cannot be opened. WHY refuse: routing on disk
only leaves disk and database disagreeing for every video in a worklist, and
opening a missing file would create an empty database, which is just a new
decoy.

A video the daemon is working on is DEFERRED, not routed: watcher state
`dlc_queued`, `dlc_running`, `dlc_complete`, `processing`, `processed` or
`archiving` (`route_cli.IN_FLIGHT_STATES`), checked before any flag is written.
It prints `wait`, carries `deferred: true` with `--json`, and does not make the
exit code 1. WHY: the command now writes the daemon's live database. Setting
'triage' underneath a running pipeline makes the pipeline's own 'processing' ->
'processed' write an illegal transition, and the daemon marks the video failed
with fresh outputs in Processing and old outputs in the queue; a 'processed' or
'archiving' video's Analyzed copy is older than what the daemon is about to
archive. WHY not exit 1: an integrator treats a failing exit as an
error, and a video that is merely busy should just be offered again on its next
run.

THE ARCHIVE STEP WAITS FOR A BUNDLE STILL BEING BUILT

`_archive_to_nas` already skips a video whose bundle sits in a queue on disk and
adopts the queue state. It now also skips -- without touching state -- a video
with a `<queue>/.incoming/<stem>/` folder. WHY: the queue check looks for
`<queue>/<stem>/`, which only appears when the route's final rename runs; until
then, archiving would file the leftovers while the rest of the bundle is on its
way into the queue. The next cycle sees the published bundle, or the route
failed and the files are where they were.

THE ARCHIVE STEP ADOPTS A QUEUE FOLDER ONLY IF IT HOLDS THIS RUN

A folder named after the video in a review queue is not always that video's
bundle. When a return cannot delete a file the review tool still has open (the
.mp4, typically), a husk holding just that file stays behind in the queue.
`_archive_to_nas` does not adopt the queue's state for such a folder: the clean re-run that follows the person's answers would be forced back to 'triage', the return scan would read the husk as a failed segmentation, and the video would go to deep review as a bare .mp4 for a person to clear a second time. The folder counts (`queue_folder_holds_this_run`) as this
run's bundle only when this run's results are no longer in Processing (every
route moves them out together, the processing manifest among them -- this is
what the bench-disagreement router does), or when the folder's routing record,
written after this run, lists the processing manifest as a file it failed to
move. Otherwise the run is archived, a warning names the leftover, and the
return scan files the leftover away. A routing record that cannot be read keeps
the old, cautious behaviour.

THE REVIEW MANIFEST NAMES THE CHOSEN POSE

`review_gate._write_review_manifest` records `select_pose_file` over the bundle's
`<stem>DLC*.h5` files as `canonical_dlc_h5_path`, not the first name sorted.
WHY: the review tools trust that pointer before choosing for themselves, and a
bundle holding two pose generations sorted the OLD model's file first.


---

## extra GPU nodes cannot re-pose finished videos, spin on collage claims, or touch Processing/Posed

Several GPU nodes (watcher.mode "dlc_pc", `DLCOrchestrator`) share the collage
intake folder Unanalyzed/Multi-Animal. One processing server
(`ProcessingOrchestrator`) is the only node that takes posed videos in from
Processing/Posed (`Paths.DLC_STAGING`). Three defects had to be fixed before
more GPU nodes could join. Each is described below: what the code does now, why,
and what an operator sees in the watcher log.

FINISHED OR HELD WORK IS NEVER POSED AGAIN

Before, only adopting a video from Unanalyzed/Single_Animal asked whether it
was already finished. Cropping a collage and running DLC did not. A node with a
new, rebuilt or partial database therefore re-cropped and re-posed finished
children, wasting GPU time, and fed duplicate processing and archiving
downstream.

`DLCOrchestrator._already_done_or_held(stem)` now asks the shared drive, never
the node's own database, which is exactly what cannot be trusted here:

  * a bundle folder `Processing/Review/triage/<stem>` or
    `Processing/Review/deep_review/<stem>`, or `<queue>/.incoming/<stem>` (a
    route into that queue still being built), means a person holds the video.
    Posing it again would build a second result beside the one under review.
  * `<stem>_processing_manifest.json` in the video's archive folder
    (`archive.core.get_archive_destination`) means it was analysed and filed.

The queues are checked first, because a video held for review can also have an
older manifest in the archive; `_archive_to_nas` uses the same order.

It is asked at four points:

  1. Adopting a single from Unanalyzed/Single_Animal (as before, now including
     review holds). Asked before the single is claimed, so a video that needs
     no pose is never moved into .inflight (see "videos can be dropped into
     either Unanalyzed folder at any time", below).
  2. Before cropping. A child's name follows from the collage filename
     (`collage_provenance.expected_offspring`). If EVERY child is finished or
     held, the collage is not copied or cropped. Each child row is recorded in
     its real state, the collage becomes 'cropped' locally with
     videos_created = 0, and the shared claim is marked 'cropped'.
  3. After cropping, for each child. A finished or held child is recorded, not
     queued for DLC. A child whose row on this node has already moved past
     discovery (for example 'dlc_running') is left exactly as it is.
  4. Just before DLC inference, as the last line of defence for rows queued
     another way. The run is refused and the row is set to the state the drive
     shows. Exception: a re-pose request (mark_reason starting "re-pose
     request") for an archived or deep-review video is posed, because posing
     a finished video again is what the request asks for. A triage hold is
     refused, as the re-pose consumer refuses it.

A child recorded this way has source_path "(no file on this node)"; see
WATCHER_DB_DICTIONARY.md.

In the log (INFO): `<stem>: already analysed and filed in the archive;
recorded as 'archived', not queued for DLC`, and `Collage <name>: not cropped:
all N expected child video(s) are already analysed or held for review`. When a
refused video's copy is still in DLC_Queue, a WARNING names the file and says
it is not removed automatically. A hold is a queue folder (or the
`.incoming` folder of a route still being written) that holds at least one
bundle file; an EMPTY queue folder is residue, not a hold. WHY not delete the
copy all the same: the check only sees that the queue folder holds files, not
that they are this same video, complete -- and a crop is deleted only once a
copy elsewhere is verified. Delete such a file by hand to free the space (the
same leftover existed before; it is not closed here).

Re-pose requests: a GPU node copies 'triage' into its own rows, but only the
processing server's review-return scan ever moves a video out of triage. So a
GPU node's 'triage' row could outlive the hold and refuse every re-pose request
for that video until a restart. `repose.consume_requests` now re-drives a
'triage' row whose bundle is no longer in the triage queue
(`repose._held_in_triage_on_disk`). If that cannot be told (no queue
configured, an unreadable share), it keeps refusing.

COLLAGE CLAIMS FAIL CLOSED, EXPIRE, AND ARE GIVEN BACK

The claim is a row in the `pipeline_collages` table of watcher_central.db on
the shared root: the collage filename, the holding node, the state ('cropping'
or 'cropped') and claimed_at. It is not in the results database (central_db). Before, claims failed
OPEN: a claim error, or a coordinator that never started, cropped anyway. A
lost claim counted as progress, so the node re-picked the same collage at full
speed and copied its whole watcher.db to the share after each attempt. A claim
was never released or expired, so a collage whose crop failed on the claiming
node was blocked for every node, for good.

The rules now, each with its reason:

  1. No coordinator, no crop. If the coordination database cannot be opened at
     startup, collages are not even offered to the work loop (offering one only
     to refuse it would copy watcher.db to the share every poll). The database
     is tried again every 5 minutes, with no restart needed
     (`_COORDINATOR_RETRY_S`). Posing and staging carry on meanwhile.
     Log: WARNING at startup, then `Collage claims are unavailable on this node
     since <time> (<reason>)` every hour for as long as it lasts; INFO
     `Collage coordination database is available again` when it recovers.
     Cross-node recovery runs only at the next restart, because it rewrites
     rows and must not run under live work.
     WHY: a node that started while the share was still coming up would otherwise crop every collage without a claim, and a restart would be the only cure.
  2. A claim check that raises (share or database trouble) means no crop this
     poll. The collage stays 'stable' and is tried again next poll. Log: one
     WARNING per collage per outage, `could not check the shared claim`; a
     check that works in between re-arms it. WHY: an error is evidence of
     neither "mine" nor "another node's". Treating it as "mine" is how every
     node cropped the same collage whenever the share blinked.
  3. Claim held by another node:
       * that node FINISHED the crop (claim 'cropped'): the collage is recorded
         'cropped' here for good, and the processing log (step 'claim', status
         'skipped') names the node. INFO `already cropped by <node>`.
       * the claim is live: the collage stays 'stable' and is not offered again
         for 30 minutes (`_CLAIM_RECHECK_S`), then the claim is asked about
         again. INFO `claimed by <node> ... asked about again in 30 minutes`.
         The wait is kept in memory, so a restart asks once more straight away.
     In both cases the handler reports no progress, so the loop sleeps instead
     of spinning. WHY not park a live claim for good: that claim can still be
     given back after a failed crop, or go stale. With two or three GPU nodes,
     every node that had looked would otherwise never crop the collage.
  4. Stale claims. A 'cropping' claim held by another node with claimed_at
     older than 24 hours (`COLLAGE_CLAIM_STALE_S`, the same value and reasoning
     as `repose.STALE_S`) is taken over by a conditional update. Of two nodes
     racing for it, exactly one wins. Log: WARNING `took over the crop claim
     <node> left in 'cropping' ...`. Two safeguards:
       * A holder that re-uses its own 'cropping' claim restarts claimed_at.
         WHY: age is the only evidence. A holder that came back after a day and
         cropped under its old timestamp would otherwise be taken over mid-crop.
       * A stale claim is NOT taken over while any child of the collage has a
         row in `pipeline_videos`, matched by collage_id or by the child names
         the collage filename implies. Log: WARNING `... NOT taken over -- a
         second crop would pose them again`, repeated each time a node asks.
         WHY: a stale 'cropping' row does not mean nothing was cropped. The
         holder may have queued children and then failed, or finished and
         failed only to record 'cropped'. Its children then sit in its DLC
         queue, in Posed or on the processing server, where the finished-work
         check cannot see them. This is also why a cropped child is now synced
         to `pipeline_videos` as 'dlc_queued' the moment it is queued, not
         first at 'dlc_running'.
  5. After a failed crop the holder gives the claim back (deletes the row),
     unless this node carries any child of the collage: queued by this attempt,
     or left in flight here by an earlier one. Then the claim is kept, with a
     WARNING `crop failed while this node carries N child video(s) of it;
     keeping the shared claim`. The node retries its own failed collage on
     later scans (`discover_new_collages` re-validates a failed collage whose
     file is present, up to watcher.max_retries). A finished claim is never
     given back. WHY: once a child is on this node it will be posed here, and a
     second crop elsewhere would pose it twice.
  6. 'cropped' is written to the shared claim only while this node still holds
     it. A failed write is a WARNING (`the shared claim could not be marked
     'cropped'`) and is retried every poll until it lands. WHY: before, it was
     a debug line. Since claims can be taken over, a missed 'cropped' could
     otherwise let a finished collage be cropped again a day later. If the
     claim turns out to belong to another node by then, a WARNING says so (`no
     longer held by this node ... a person should check that its child videos
     are not posed twice`).

When a collage stays in the intake folder and no node crops it:

  * Look in each GPU node's watcher log for the collage name.
  * `NOT taken over` repeating means its holder left it half-done. If that node
    will run again, starting its watcher lets it finish. If it will not, a
    person first decides which children are still missing (every child already
    finished or held is skipped automatically anyway). Then delete the claim
    row with any SQLite tool, while no watcher is cropping that collage:
    `DELETE FROM pipeline_collages WHERE filename = '<collage file name>';`
    The next node that polls claims and crops it.
  * `claims are unavailable` means that node cannot reach watcher_central.db
    on the shared root.

A GPU NODE NEVER READS FROM, WRITES INTO, OR REASONS FROM PROCESSING/POSED

Posed is the processing server's intake. Before, GPU handlers could resolve
files INTO it, because the search list for "where can this video's files be"
included it:

  * adopting a single could copy a Posed mp4 into the node's DLC_Queue and
    pose it a second time;
  * DLC could run with its input in Posed, and DLC writes the .h5 beside its
    input, into the shared intake;
  * staging could find the video "already there" and force-mark it 'archived'
    on the strength of another node's file;
  * the local pipeline could take its pose or video from Posed, and a re-pose
    consumer could count a Posed copy as "already going here".

`watcher/locate.py` now has an opt-out. `node_search_dirs(include_staging=False)`
and `locate_video_file` / `locate_pose_file(search_staging=False)` leave the
folder out of the search, ignore a recorded path inside it (or beneath it), and
drop an `extra_dirs` entry that points there. `locate.is_in_staging(path)`
answers the question directly.

Every GPU-side caller uses the opt-out: adopting a single, DLC inference,
staging, both lookups of the local pipeline, the re-pose consumer's
`_local_file_exists` and `resolve_request_video` (which also refuses a request
whose recorded path points into Posed; the request waits and is served from
the archive), `repose.archived_video`, and cross-node recovery at startup. The
re-pose publish pass on a GPU node that also processes calls
`publish_pending(staging_dir=False)` (`reads_pose_staging` is False on
`DLCOrchestrator`). The processing server's own intake from Posed is unchanged.

Staging decides "already staged" by what THIS call staged, never by what sits
in Posed. The pose recorded on the row is the one this call moved there
(`_own_staged_pose`). A stage that was cut short leaves the mp4 in Posed and
this node's pose in its DLC_Queue; resuming it stages the leftovers and marks
the video 'archived' only on a pose it staged itself. With nothing of its own
left, the row becomes 'unresolvable': INFO `already in NAS staging
(Processing/Posed) and no file for it on this node; left for the processing
server`. The files in Posed are left untouched. WHY 'unresolvable' and not
'failed': nothing went wrong with the video (this node may even have staged it
fully and been stopped before recording that). 'failed' is a retry state that
reads as a verdict on the data, and its ERROR trace would fill the failed
count with videos already safely with the server.

Every no-work path in the GPU handlers now returns False, so the main loop
sleeps for a poll interval instead of re-picking the same row at full speed.

Known gaps, not yet closed: `WatcherDB.register_video` called without a
source_path, and `mousereach-watch-unresolvable --retry`, still search with the
default folder list, which includes Posed. Neither runs in the GPU work loop's
normal path. [`--retry` is closed: see "failed and unresolvable videos -- state changes, resets, retries and re-drives" near the end of this document.]

---

## the watcher pauses itself while a recording program runs

WHY. A GPU node that is also a recording PC poses videos whenever nobody is
recording. A pose takes the GPU, CPU and disk for many minutes, and a recording that
drops frames because of it is behaviour that can never be filmed again, while a
pose can always be run later. A node cannot know a recording schedule; what it
can see is whether the recording program is open, and operators close it when
they are not recording. So the watcher pauses itself while a configured
program runs, and recording always wins. Code: `watcher/recording_guard.py`,
`dlc/core/interruptible.py` and `interruptible_worker.py`, and
`BaseOrchestrator` / `DLCOrchestrator` in `watcher/orchestrator.py`.

WHAT PAUSES THE WATCHER

Two independent causes, answered in one place (`recording_guard.pause_reason`)
so the watcher, the Watcher Control panel, the CLI and the dashboard health line
use the same words:

  1. The hand pause: `watcher_paused.flag` in the processing root, set by
     `mousereach-watch-toggle --pause` (or the plain toggle) or the panel's
     Pause button. Checked first. Reason text: `paused by hand
     (watcher_paused.flag)`.
  2. A recording program: any name in `watcher.pause_while_running`. EMPTY BY
     DEFAULT, and empty means exactly the behaviour from before: no process is
     ever listed and the pose runs in-process as it always did. Names match
     case-insensitively on the program name only; a pasted full path or a
     name without `.exe` still matches (`recording_guard._match_key`). WHY so
     forgiving: a name typed slightly differently from Task Manager must not
     silently fail to protect a recording. On Windows the process list comes
     from one system snapshot (`windows_process_table`); psutil elsewhere or as
     a fallback. WHY not psutil on Windows: it opens each process in turn, and
     one listing took over a minute and a half on a busy machine, while the
     check runs every few seconds. The list is re-read at most every 5 s.
     Reason text: `recorder.exe is running`.

If programs are listed but the check cannot run (no process list, psutil
missing, the listing raises), the reason is `cannot check for recording
programs: ...` and the watcher stays PAUSED. WHY: the one outcome this exists
to prevent is posing on top of a recording; an idle node is visible and
recoverable, a spoiled recording is not.

WHEN IT RESUMES

The hand pause ends when the flag is removed (`--resume`, Resume). A recording
pause ends only after every listed program has been closed for
`watcher.pause_resume_grace_seconds` (default 120). The timer starts at the
first check that finds none running; opening one again restarts it; after a
check that could not run, the grace period applies too, because that check may
have hidden a recording. Reason text meanwhile: `recorder.exe closed 30 s ago;
resuming after 120 s`. WHY a grace period: operators close and reopen the
program between animals, and a pose started in that gap would compete with the
next recording or be thrown away seconds later. Resume cannot override an open
recording program.

WHERE THE PAUSE IS CHECKED

  * At the top of every main-loop pass (as before, now with both causes).
  * Again after the scan, right before the chosen item is started. WHY: a scan
    can take many minutes on a shared drive, and a recording that started
    during it must stop new work before it begins. The item is not touched and
    stays in its state.
  * Inside the GPU scan, before re-pose requests are taken
    (`DLCOrchestrator._scan_phase`, phase C). WHY: taking a request copies a
    whole archived video over the network onto the node's disk. The heartbeat
    of claims already held still runs.
  * The stop flag (not the pauses) is also read inside the long scans and again after them,
    before an item is started: see "a watcher restart no longer costs an hour, and the stop
    flag works inside the scans".
  * `run_once` (the panel's Run Once and `mousereach-watch --once`): before the
    scan and before every item, for the stop flag and for BOTH pause causes.
    WHY the hand pause too: it can be the only filming protection (when no recording programs are listed), and a Run Once that ignored it would pose on top of filming. The panel checks first and says why it will not
    start ("paused by hand -- press Resume first", or the recording reason).

A POSE ALREADY RUNNING

  * No programs listed: the pose runs in-process through `run_dlc_batch`,
    exactly as before, and cannot be stopped part-way.
  * Programs listed: the pose runs in a child process, `python -m
    mousereach.dlc.core.interruptible_worker <args.json>`, through
    `run_dlc_single_interruptible`. The parent asks
    `DLCOrchestrator._recording_abort_reason` once before starting (a reason
    means the child never starts) and then every 5 s. On a reason it kills the
    child and everything the child started, waits for them to exit, and
    removes ONLY this run's pose files in DLC_Queue: `<stem>DLC*` files ending
    .h5, .csv or .pickle that were not in the listing taken just before the
    child started AND whose modified time is at or after that start (2 s
    allowance for coarse file-system clocks). An earlier finished pose of the
    same video, other videos' poses and any other file survive. WHY both
    conditions: cleanup must never be able to delete a finished pose.
  * The video then goes back to `dlc_queued` with its `current_path` unchanged
    (forced if the row had meanwhile moved to a state with no legal move
    there), a processing_log row step `dlc`, status `aborted`, message = the
    reason, is written, `dlc_queued` is synced to the shared record, and
    error_count is NOT increased and `mark_failed` is not called. WHY: the video
    did nothing wrong, and a busy recording week would otherwise use up its
    retries and park it as failed. The handler reports no progress, so the loop
    sleeps and then finds the watcher paused. Log (INFO): `<video>: pose
    stopped after N s because <reason>; partial output removed, back in the DLC
    queue (not counted as a failure)`.
  * A child that finishes by itself is kept even if a stop was asked for in the
    same instant. A child that exits without writing a result is a failed pose
    (as a DLC error always was), with the end of its output quoted; its log is
    kept in the system temporary folder only when the pose failed.
  * The hand pause does NOT stop a pose that is already running. Pressing Pause
    means "start nothing new"; only a recording, which cannot be redone, stops
    a pose part-way.
  * The child cannot outlive the watcher. On Windows it is put in a Job Object
    with "kill on job close", so the operating system kills it and its
    children whenever the watcher process exits, including a closed console
    window, an ended scheduled task or a crash. WHY: before, the pose ran
    in-process and died with the watcher; a windowless child would otherwise
    keep the GPU with nothing left to stop it when recording starts. Belt and
    braces, and the only mechanism elsewhere: when programs are listed, a GPU
    watcher's startup reclaim first kills any pose worker whose watcher
    process is gone (`interruptible.kill_orphaned_workers`), and only then
    returns `dlc_running` rows to the queue, so a second pose of the same video
    cannot start beside a leftover one.

WHAT IS NOT STOPPED PART-WAY

(A crop can be stopped part-way too -- see "a crop stops too, and the node says when it is safe to record" at the end.)

An archive or staging copy already running finishes, and so does a local
pipeline run on an also_process node (segmentation, reaches, outcomes and
assignment together take a few seconds per video). The pause takes effect
after them. Only new work is blocked.

RE-POSE CLAIMS WHILE PAUSED

The scan, which heartbeats this node's claimed re-pose requests, is skipped
while paused. So the paused loop heartbeats them itself, at most once per poll
interval (`DLCOrchestrator._repose_heartbeat`, `_while_paused`); a failing
heartbeat only logs a WARNING. WHY: a claim with no heartbeat for
`repose.STALE_S` (a day) is handed back, and a long recording day would give
away work this node had already copied and queued.

SETTINGS APPLY WITHOUT A RESTART

`WatcherConfig.load` records the settings file and its modified time. On every
pause check and every 5 s poll of a running pose, the watcher stats that file.
When it has changed, `BaseOrchestrator._refresh_recording_settings` re-reads
ONLY `pause_while_running` and `pause_resume_grace_seconds`. A change of grace
alone keeps the guard and its timer; a changed list builds a new guard that
inherits the old one's grace timer (`RecordingGuard.inherit_history`), which
can only make the watcher wait longer. A file that cannot be parsed (for example
caught mid-save) changes nothing and gives one WARNING per change. Log (INFO):
`Recording-program settings changed: ...`. Every other setting still applies
at the next start. WHY: the panel, the CLI and the status commands all read the
file; a watcher that kept its start-up list would pose on top of a recording
while every screen said PAUSED. A pose or crop that was started in-process
before a program was first listed runs to its end, since it cannot be stopped.

WHAT A PERSON SEES

  * Watcher log, INFO: at start `Pauses while any of these programs run: ...`;
    once on entering a pause `Watcher PAUSED: <reason>. No new work starts;
    <what to do>.`; once when the cause changes kind (hand / recording program
    / cannot check) `Watcher still PAUSED, now because: <reason>.`; once on
    leaving `Watcher RESUMED: no longer paused (was: <reason>).`; and
    `Run-once stopped <when>: ...`. Never a line per poll.
  * Watcher Control panel: the fields "Pause while these programs are running"
    and "Resume after (seconds)" (saved by Save config, which keeps every other
    key and says right away whether a listed program is running, so a
    mistyped name shows); a label beside Pause/Resume, `Paused: <reason>` or
    `Watching for: <names> ...`; RUNNING also for a watcher started outside the
    panel, in which case Start and Run Once refuse.
  * Dashboard health line: when the watcher runs and is paused, a second line
    saying PAUSED, why, and what to do (`health.pause_line`).
  * Commands: `mousereach-watch-recorders` (--list, --add, --remove, --grace;
    edits only those two keys, atomically); `mousereach-watch-toggle --pause`,
    `--resume`, `--status` (the plain toggle still flips); a `Pause:` line and
    a `Stage folders:` block in `mousereach-watch-status`.
  * `health.watcher_running` (and the Restart processor button's targets) now
    match only the watcher itself (`health.is_watcher_command`). WHY: matching
    every command beginning `mousereach-watch` made a PC with no watcher look
    RUNNING whenever someone ran `mousereach-watch-status`.

Known gaps: a one-off status command or a freshly opened panel builds its own
guard, which cannot see the running watcher's grace countdown (it says "not
paused" while the watcher is still waiting; `mousereach-watch-status` prints a
reminder line). Two different programs with the same program name cannot be
told apart.

---

## videos can be dropped into either Unanalyzed folder at any time

The goal: people copy new videos onto the share straight off the recording PCs,
at any time, even while several GPU nodes run. Collages
(Unanalyzed/Multi-Animal) already allowed this: they wait until they stop
changing (`check_collage_stability`) and are claimed in the shared collage table
before one node crops them. Singles (Unanalyzed/Single_Animal,
`Paths.SINGLE_ANIMAL_OUTPUT`) did not, for two reasons:

  * `discover_new_singles` registered an mp4 as 'validated' the moment it
    appeared. A GPU node could copy, and pose, a file still being copied in.
  * `DLCOrchestrator._adopt_single_for_dlc` copied the file into the node's own
    DLC_Queue and LEFT THE ORIGINAL in the folder. Nothing ever removed it.
    Every GPU node without a row for that video (another node, or a rebuilt
    database) posed it again, unless an archive manifest or a review hold
    already existed.

WHAT THE CODE DOES NOW

(a) Stability wait (`WatcherStateManager._single_is_stable`). A single is
registered only once its size AND modified time have not changed for
`watcher.stability_wait_seconds`. The size rule is the collages' own
(`transfer.check_file_stable_quick`). The modified time is compared too because
some copy programs set the final size first and fill the file in afterwards.
The first sighting never counts. The sightings are kept in memory, because the
videos table has no size columns, so a watcher restart simply waits again.
Names starting with "." (a Mac's `._<name>.mp4` helper files) are never taken
in, and neither are temporary endings (.part/.tmp/.partial). A misnamed single
is quarantined only once stable. WHY: a file being copied in carries its final
name from the first byte, and moving it to quarantine mid-copy breaks the copy.

(b) The claim is a rename (watcher/single_claim.py). After the finished-or-held
check and before any copy, the node renames
`<Single_Animal>/<stem>.mp4` to `<Single_Animal>/.inflight/<machine>/<stem>.mp4`.
WHY a rename and not a marker file: a rename within one share folder is one
operation on the file server. Exactly one node's rename finds the file; every
other node's fails with "file not found". Check-then-write markers (unlike the exclusive create of `Processing/Posed/.claims`) can let two nodes both believe they won. WHY a dot-folder under the same folder: a same-folder rename never
crosses a volume, and readers that list only the top of the folder never see a
claimed video as waiting a second time. The claim also sets the file's modified
time to now, because a rename keeps the old time and a video copied in last
week would otherwise look like a stale claim at once.

(c) What each outcome records, and what an operator sees:

  * claimed: row 'dlc_queued'; log INFO `<stem>: taken from the shared singles
    folder (held in .../.inflight/<machine> until handed on); adopted onto this
    node and queued for DLC`.
  * another node's rename won: nothing recorded against the row on that pass,
    one INFO `not taken from the shared singles folder`. On the next pass the
    row becomes 'unresolvable' with reason `gone from the shared singles folder
    before this node took it: <machine> took it for pose ...`
    (`single_claim.LEFT_FOLDER_REASON`). If the file comes back (see (e)), the
    intake scan validates the row again by itself.
  * the rename was refused while the file is still there (normally still being
    copied in; also a video player holding it open, or an account that may
    read the folder but not rename in it): the row stays 'validated' and is
    parked for 2 min (`_SINGLE_REFUSED_BACKOFF_S`), so the collages behind it
    are still cropped. INFO the first time. One WARNING naming the file and the
    likely causes once the refusal has lasted 10 min.
  * a same-named file is in the folder while ANOTHER node holds a claim on that
    name (someone copied the batch in again): not claimed, not posed. The row
    becomes 'unresolvable' with reason `a second copy of a video another node
    already holds for pose ...` (`single_claim.DUPLICATE_OF_CLAIM_REASON`),
    which is never re-driven, and a WARNING asks a person to delete the second
    copy. WHY: posing it would put two poses of one name into Processing/Posed.
  * the copy onto the node failed: the claimed file is put back in the folder,
    and the row is 'failed' with a reason starting "could not copy it from the
    shared singles folder into the DLC queue". The singles intake offers it
    again by itself an hour after the failure, while its failure count is below
    `watcher.max_retries` and the file is back at the top of the folder, stable
    and claimed by no node (see "A GPU node retries a single whose copy into
    its DLC queue failed" in "failed and unresolvable videos -- state changes, resets, retries and re-drives"). When
    the retries are used up it stays 'failed': fix the cause (a full disk, a
    dropped share), then run `mousereach-watch-reprocess <stem>` -- with the
    file back at the top of the shared singles folder the reset puts the row
    to 'validated' and any GPU node takes it.

(d) The claimed file is removed only once the video's next copy is confirmed
(`_retire_claimed_single`): the staged mp4 in Processing/Posed (or, if the
server already took it in, the stage's own verified copy), the archived mp4
after a local archive, or the mp4 inside a review bundle. The next copy must
have the same size. Otherwise it is kept, with a WARNING naming it. A removal
is logged as processing_log step 'single_claim'. WHY never earlier: until the
video moves on, the claimed file may be the only copy on the share, since the
node's queue is on its own disk.

(e) Claims that end without the video moving on:

  * Every scan and every paused poll refreshes (touches) this node's claims
    whose rows are still being worked or were handed on
    (`_CLAIM_KEEPALIVE_STATES`). A claim whose row is failed, unresolvable or
    missing is not refreshed, and is given back to the
    folder at once (`_give_back_abandoned`, WARNING). WHY: refreshing a claim
    this node has given up on would hold the only shared copy from every other
    node for as long as this node runs.
  * A failed pose, or a queued or posed video with no local copy left, gives
    the claim back to the folder at once (`_release_claim_given_up`, WARNING).
  * After 3 pose failures in a row the node takes no new singles for 30 min
    (`_POSE_FAILURE_BRAKE`, WARNING). WHY: a node whose DeepLabCut is broken
    would otherwise claim and fail every single dropped on the share.
  * Every running GPU node sweeps for claims untouched for 24 h
    (`single_claim.STALE_S`, the re-pose request rule) -- or untouched for 3 h by a holder whose status report has also been quiet for
    3 h (see "a node keeps only what it starts") -- at most
    every 300 s, never while paused, and moves each back to the folder
    (WARNING). It never
    deletes and never overwrites. If a same-named file is already back in the
    folder, nothing moves, and a WARNING asks a person to keep one copy. That
    warning repeats at most once a day. Trade-off: a node that comes back after
    more than a day may pose a video another node has since taken.

(f) The processing server's `_rescue_misfiled_singles` still moves a pose-less
stray mp4 from Processing/Posed to the TOP of Unanalyzed/Single_Animal. It
skips any name a node holds in .inflight, and never moves anything into the
claim folder.

(g) Readers count a claimed single as waiting in Unanalyzed/Single_Animal,
never as lost or as a mismatch: `mousereach-reconcile` (detail `claimed
by <machine> for pose`, plus `not refreshed for N h -- that machine's watcher
may be stopped` once a claim is more than an hour old), the census (crop_dlc),
the dashboard folder scan ("cropped", with `claimed_by`), the collage
downstream index, and `mousereach-watch-process-animal` (lists them as already
being posed and does not queue them again).

Known gaps:

  * GPU nodes still running older code copy singles without claiming, so a
    double pose stays possible until every node runs this version.
  * `mousereach-watch-process-animal` copies singles into a DLC queue
    without claiming them. (`mousereach-crop --queue`, `mousereach-prep` and
    the crop tab no longer do: they put the videos in the
    shared singles folder, where a watcher claims them.)
  * Originals that the old adoption left behind in Single_Animal are not cleaned
    up. A node that has a row for one skips it. A node without a row checks the
    archive and review holds before it would claim one.
  * Only a running GPU watcher sweeps stale claims. In a lab with a single GPU
    node, a claim that node gave up on comes back only after that node runs
    for 24 h without refreshing it; reconcile shows its age meanwhile.
  * A losing node's row is recorded 'unresolvable' (with a WARNING), and the
    dashboard health line counts it with the other unresolvable rows.

---

## a crop stops too, and the node says when it is safe to record

WHY. Pausing for a recording program was not immediate. A pose stopped within
seconds, but a crop already running finished first -- up to eight ffmpeg
re-encodes, minutes of CPU and disk -- so an operator who opened the recording
program had to wait, with nothing on screen telling them when the machine was
theirs. Re-cropping a collage costs minutes of a machine nobody is using; a
recording that drops frames is behaviour that can never be filmed again. Code:
`video_prep/core/crop_interruptible.py` and `crop_worker.py`,
`watcher/record_notice.py`, and `BaseOrchestrator` in `watcher/orchestrator.py`.

A CROP ALREADY RUNNING

  * No programs listed: the crop runs in-process through `crop_collage`,
    exactly as before, and cannot be stopped part-way.
  * Programs listed: the crop runs in a child process, `python -m
    mousereach.video_prep.core.crop_worker <args.json>`, through
    `run_crop_collage_interruptible`. The parent asks
    `BaseOrchestrator._recording_abort_reason` once before starting (a reason
    means the child never starts) and then every 2 s. On a reason it kills the
    child and everything it started, and removes ONLY this run's output in the
    working folder: files ending .mp4 (a cropped single) or .json (the crop
    manifest) that were not in the listing taken just before the child started
    AND whose modified time is at or after that start (2 s allowance). The
    collage copy itself (.mkv) and every older file survive. The child is tied
    to the watcher by the same Job Object as a pose, so it cannot outlive it.
  * The collage is then put back to `stable` with `force_collage_state` (WHY
    forced: `cropping` may only move to `cropped` or `failed`, and this is
    neither -- the collage is simply waiting again), a processing_log row step
    `crop`, status `aborted`, message = the reason is written, and the local
    copy of the collage is deleted. The collage is NOT marked failed, so it
    keeps its retries, and `_release_claim_after_failed_crop` is NOT called:
    the shared claim stays with this node, which comes back to the collage.
    The handler reports no progress, so the loop sleeps and then finds itself
    paused. Log (INFO): `Collage <name>: crop stopped after N s because
    <reason>; partial singles removed, waiting to be cropped again (not counted
    as a failure)`.
  * A crop that finishes by itself is kept even if a stop was asked for in the
    same instant. A child that exits without writing a result is a failed crop,
    with the end of its output quoted and its log kept.

WHAT THE PERSON AT THE MACHINE SEES

`watcher/record_notice.py` shows two Windows message boxes on that machine,
from a background thread (the watcher never waits for a click), at most one of
each per recording episode:

  * "MouseReach is stopping" -- the first time the recording guard gives a
    reason while work is running (asked from `_recording_abort_reason`, which
    the running pose or crop polls). It says to wait for the next message.
  * "Safe to record" -- from the pause check at the top of the main loop, which
    is only reached between work items. So by then the pose or crop has already
    been killed and nothing of ours is running: the GPU and disk are free.

When the watcher resumes, `RecordNotices.back_to_work` CLOSES both boxes (found
by window title, only our own titles) and then arms the next episode. WHY closing
them: nothing dismisses a message box by itself, so a "Safe to record" box could
stay on screen after the recording program was closed and the node had gone back
to work -- the last thing the operator saw would say the machine was free while it
was posing again. A box that cannot be shown OR closed (no desktop, not Windows, a failing
call) is logged at DEBUG and changes nothing -- the INFO log lines are written
either way.

On a node with nothing in flight, opening the recording program pauses the
watcher and shows only the "Safe to record" box; closing it resumes work after
the grace period plus up to one poll. The "MouseReach is stopping" box does not
appear then, correctly: it is raised from `_recording_abort_reason`, which only
runs from inside a pose or crop. Turned off with `watcher.notify_safe_to_record:
false`; it is on by default but says nothing at all on a node with no recording
programs listed, which is every node that does not record.

STILL NOT STOPPED PART-WAY

An archive or staging copy already running finishes (seconds to minutes; a
half-copied file on the share is worse than the wait), and so does a local
pipeline run on an also_process node -- segmentation, reaches, outcomes and
assignment together take a few seconds per video.

---

## startup recovery no longer re-adopts pathless rows

WHY. `PipelineCoordinator.recover_local_db` has two branches. The one that
registers a video the local database has never seen already asked "are the files
actually on this node?" before adopting a working state (NODE_LOCAL_STATES), and
recorded the row as unresolvable when they were not. The branch that ADVANCES a
row the database already has did not ask. So a pathless local row was forced to
the remote working state on every restart, selected by the work loop, failed to
stage ("no video file for it on this node"), and dropped back to unresolvable --
which sorts below the remote state, so the next restart repeated it.

Each such row cost one work slot on every startup, indefinitely. Nothing was
lost and no video was harmed; the node simply could not reach real work for the
first minutes after each start.

The advance branch now applies the same test: a remote state in
NODE_LOCAL_STATES whose file cannot be located here (search_archive=False,
search_staging=False, as in the other branch) marks the row unresolvable once --
and leaves it alone if it already says unresolvable -- instead of advancing it.
States that live on the share (archived, crystallized, triage, deep_review) are
adopted exactly as before, with no file search at all, because adopting them is
how a node learns not to redo finished work.

Tests: `tests/test_coordination_recovery_pathless.py`.

ONE LAYER DOWN: THE WORK LOOP STILL SELECTED THEM (fixed the same day)

Recovery no longer creates such rows, but the GPU node's staging bucket still
OFFERED every `dlc_complete` row, placeholder included. The handler then spent a
whole poll interval rediscovering what the row already said -- one row per poll,
delaying the real work queued behind them.

`DLCOrchestrator._select_work_item` now filters that bucket on the NO_FILE_HERE
placeholder before `_pick_from_pool` sees it. A row with NO recorded path is still
offered, because `locate_video_file` may find its file -- that is how a node picks
up work which genuinely is here. The retirement path itself is unchanged. The
constant is read from `watcher.db` with a getattr fallback rather than through
`self.db`, so a caller holding a database double is not coupled to it.

Tests: `tests/test_work_selection_skips_known_pathless.py`.

## every cycle says where its time went

**What was wrong.** The watcher's loop scanned for work, picked ONE item, did it,
and started again (the processing role no longer does: see "the processing
watcher works through ready items between scans"). None of the scans recorded
how long it took. On a
processing node, a video's pipeline step could take seconds while the next item
started many minutes later, and the log showed a version scan followed by
minutes with no line at all, so the time could not be attributed to any step.

**What changed.** `src/mousereach/watcher/cycle_timer.py` times every phase of
a cycle (`version and review scan`, `scan`, `pick`, `work`) and, on a
processing_server-mode node, each part of the scan separately (`stale claims`,
`re-pose adoption`, `misfiled singles`, `posed discovery`, `review return`,
`collage retirement`). When a cycle takes 5 seconds or more, one INFO line
names every step:

    Cycle 512.4 s: scan 491.0 s [stale claims 0.1, re-pose adoption 2.0,
    misfiled singles 1.2, posed discovery 9.8, review return 477.6],
    pick 0.4 s, work 21.0 s

A single step of 5 seconds or more is also logged as it finishes
(`Cycle step scan/review return took 477.6 s`), so a step that never finishes
can be found from the last one that did.

**How to use it.** Search the watcher log for `Cycle ` to see the time budget
of each cycle. Nothing about what the watcher does has changed; it only says
how long each part took.

Tests: `tests/test_cycle_timer.py`.

## the posed-video folder is listed once per pass

**What the cycle timing showed.** On a processing node with a large posed-video
backlog, most of a cycle went to the `misfiled singles` step, not to the video.

**What was wrong.** `misfiled singles` (`ProcessingOrchestrator._rescue_misfiled_singles`)
runs on every cycle and looks for a video left in `Processing/Posed` without a
pose. For each video in that folder it listed the whole folder again, twice: once
to look for the video's pose file, once for a half-written file. The folder is on
the shared drive and holds every posed video waiting to be analysed together with
its pose files, so with many videos waiting that was two listings of a large
folder per video, every cycle.

**What changed.** The folder is listed once per pass; the pose and half-written
checks look names up in that one listing. What the check decides is unchanged (all
its earlier tests pass unchanged); only the number of listings is.

Still to address, from the same timing: the 30-minute version and review scan
and the 3-hourly collage retirement run inside the work loop,
so the cycle that hits them stops all work until they finish.

Tests: `tests/test_misfiled_video.py::test_the_folder_is_listed_once_per_pass_not_once_per_video`.

---

## a node keeps only what it starts; a stopped node's videos come back in hours

**What was wrong.** A GPU node that cut a recording kept every one of its videos
(up to eight) claimed in its own `Unanalyzed/Single_Animal/.inflight/<machine>/`
folder and in its local DLC queue, and posed them one at a time. It kept them
claimed through a pause -- a recording node may pause for a whole recording day
-- and another node could take them over only after the claims had gone
untouched for a day. So videos waited on one machine while the other GPU nodes
had nothing to do.

**What changed** (`watcher/single_claim.py`, `DLCOrchestrator` in
`watcher/orchestrator.py`):

1. **A node keeps only what it is about to start.** After cutting, a node keeps
   `single_claim.KEEP_AHEAD` (2) videos queued for its own GPU -- the next one
   and one ready behind it. Every further video of the recording is copied into
   the top of `Unanalyzed/Single_Animal` under a temporary name and renamed into
   place (`publish_to_front_door`), unclaimed, so any node -- this one included
   -- takes it the ordinary way. The cutting node's row for it is parked
   `unresolvable` with the reason "in the shared singles folder for any node to
   take" (`SHARED_REASON`), which the intake re-drives once the file is in the
   folder and stable: if no other node takes it, the cutting node does. A video
   that cannot be put in the shared folder is kept, as before.
2. **Pausing gives back what has not started.** Whenever a node is paused, every
   claimed video still waiting in `dlc_queued` goes back to the shared folder
   (`_give_back_unstarted`). Its local queue copy is removed once the shared
   copy is confirmed the same size (a node re-adopts whatever it finds in its
   local queue when it starts, and would pose the video while another node does
   too). A video being posed when the pause starts finishes and is not given
   back.
3. **A video a node has given up on goes back at once** (row failed,
   unresolvable, quarantined or missing), instead of waiting a day to go stale
   (`_give_back_abandoned`).
4. **A stopped node's videos come back in hours, not a day.** A claim goes back
   to the folder when its holder's status report
   (`Processing/.node_status/<machine>.json`) has been quiet for 3 hours AND the
   claimed file itself has not been touched for 3 hours -- all times read from
   the file server, never from the machines' own clocks, which can disagree by
   many minutes (`watcher/claim_marker.py`, `GONE_AFTER_S`). Both are required so a
   live node whose status writes alone fail keeps the videos it is working. The
   one-day rule for an untouched claim stays, for nodes still running older code.

**What a person sees.** Videos cut by one machine appear in
`Unanalyzed/Single_Animal` and are posed by whichever GPU node is free. A
paused machine's queue empties into that folder. The log says each time:
"put in the shared singles folder for any node to take", "Paused: gave back N
video(s) not yet started", "... has stopped running (no status report for over
3 h); returned to the shared singles folder".

**Mixed versions.** A node on older code keeps its old behaviour (it keeps
everything it cuts), which is safe; it takes shared videos the ordinary way.
Every node should run this code for the sharing to be complete.

Tests: `tests/test_singles_intake_claim.py` (the tests after "a stopped node's
videos come back").

## the review-return scan finds a pose left on this node, retries failures hourly, and re-reads only what changed

**What was wrong.** Three things:

1. Human-cleared deep-review videos could never return. An
   older divert between the queues had moved only the mp4 into deep review and left
   the pose and every result in the processing folder of the node that ran the video.
   The return searched the bundle, its manifest, Analyzed and pose staging -- not the
   folder it delivers to, nor the pose the video's own row names -- found nothing,
   logged an ERROR and tried again on the next scan, two minutes later -- thousands of
   ERRORs per video, each try spending seconds searching Analyzed.
2. Every scan re-read every triage bundle's segments, outcomes, assignments and review
   files to decide whether it was cleared: seconds of each two-minute scan, although
   almost no bundle changes between scans.

**What changed** (`watcher/review_return.py`):

1. The resolver also looks in the processing folder the return delivers to, and at the
   pose the video's row records, accepting only a pose of the declared model (the rule
   pose staging already had). Such a pose is used in place.
2. A return that cannot go ahead (no pose, or files still in the queue's build folder)
   is tried again after an hour (`RETURN_RETRY_S`), not every scan. The ERROR says so.
   The wait is kept in memory, so a watcher restart tries each once more -- and so does a
   press of **Run the pipeline now** or choosing the video with **Run chosen videos...**
   (see "one press takes back every finished review, and says how many").
3. A triage bundle's verdict is reused until the bundle changes: each scan lists the
   bundle's files with their sizes and modified times (one cheap listing per bundle)
   and the video's ground-truth file, and re-reads the bundle only when either changed
   -- a person saving an answer changes the bundle, so it is read on the next scan.
   (The verdicts are also kept on disk across a watcher restart, under a stricter
   key: see "a watcher restart no longer costs an hour, and the stop flag works inside the scans".)

Tests: `tests/test_review_return_local_pose.py`.

## ASPA recordings can be brought in by a list of sessions

`mousereach-aspa-import-collages --sessions-file <list>` (`aspa/import_collages.py`) copies
in only the archive recordings that hold at least one listed session, in the list's order,
instead of whole cohorts. A session is one animal's tray run, `{date}_{animal}_{tray}{position}`,
written the lab's way or the pipeline's; one per line, `#` comments allowed. WHY: a recording
holds eight animals, and the sessions one question needs sit in far fewer recordings than
their cohorts. The dry run prints how many recordings would come in, every listed session that
has no recording in the archive, and every recording the pipeline already has. A recording
already in the intake folder, or cut and moved to `Analyzed/Multi-Animal`, is never copied
again (this also applies without a list).

Lists can be kept in the pipeline's `priority_lists/` folder (data only). Tests: `tests/test_aspa_import_by_sessions.py`.

## a segment counts as answered only when the answer is about its frames

**What was wrong.** Four places decided whether a person had answered a segment -- the
review gate (may a freshly run video be archived?), the review-return scan (may a bundle
leave the queue?), the review tool's queue view, and the queue index -- and all four
counted an answer by the segment NUMBER it was written against. The results step matches
an answer by the FRAMES the reviewer saw (schema 1.1 `segment_span`). After a person
re-cut a video, an old answer for "segment 7" -- about other footage -- counted as
answering today's segment 7: the video left review, the results step correctly ignored
the answer, and today's segment 7 reached the data unwatched. An integrator's bench check
could then find the disagreement and send the same videos back on every run, and the return
scan would release them again within minutes, with nobody looking.
Separately, a segment shorter than 5 frames was always treated as a segmenter artifact,
even when a person had cut it.

**What changed.** One definition, `causal_review_io.answered_segments`: a CURRENT segment is
answered when a review record's frames match it (`index_review_by_segment`, the matching
the results step already used) and the record is an answer (`is_answered`: not a `reviewed: False` placeholder, and for a pellet an outcome other than
`triaged`, `uncertain` or none -- a pellet whose outcome was left unpicked is open).
`triage_status.resolved_segments(review, segments_doc)` uses it; the gate, the return scan,
the review tool and the queue index all pass the video's segments document. Without a
segments document, answers still count by number (the only handle there is). When the
segments document says `boundary_source: "human"`, short segments are real: answers about
them are matched and applied, never dropped as artifacts: a person's segmentation is what
gets logged, even when a range is short.

**What a person sees.** A video whose earlier answers no longer line up with its current
segments stays in (or returns to) the triage queue until the segments nobody has watched
are answered; the review tool lists it as not done. An answer is never applied to footage
nobody looked at.

Tests: `tests/test_answered_means_matched_by_frames.py`.

**The import copies on the file server.** `--sessions-file` does not read each recording into the machine running the import and write it back to the same share, which could fill the machine's network link and slow every other job on it (intake, analysis) for as long as the import runs. It copies with the system copy (`CopyFileW`), which, between folders on the same share, the file server
performs itself, with no data through the importing machine
(`aspa/import_collages.copy_file`). A stopped run's half-written `.partial` file is replaced
by the next run.

## intake finds a video's files by name first; retirement waits an interval after start

**Intake.** Taking a posed video in could take minutes, almost none of it copying: finding the
video's files (`ProcessingOrchestrator._get_associated_files`) listed the posed-video folder
and asked the share "is this a file?" for every entry -- thousands in a busy folder -- before
looking at the name. It now tests the name first and lets the listing's own entry answer the
rest. Same files found; intake takes seconds.

**Collage retirement** (finished recordings to `Analyzed/Multi-Animal`) first runs one
interval (3 h) after the watcher starts instead of at start. It reads every processing
manifest in Analyzed -- many minutes on a busy share -- the work loop waits for
it, and a restart is exactly when a backlog is waiting. Nothing waits on retirement.

Tests: `tests/test_intake_lists_names_first.py`.

## the version scan reads folder listings, not one file at a time

**What was slow.** The half-hourly version and review scan (`ReprocessingScanner.scan`) checked
every archived video separately: its manifest's modified time (one network round trip each),
each place its review might be (`resolve_review_path`: the triage bundle, beside the canonical
video, the durable store -- several missed lookups each), and the review's sha256 (re-read every
pass). With a slow share and a large archive, a warm pass could take many minutes, every 30
minutes, and the processing node's work loop waited for all of it.

**What changed.** One listing of each `Analyzed/<project>/<cohort>` folder gives every manifest,
features file and modified time (`ReprocessingScanner._index_archive`; never inside a superseded
folder). Every video's review comes from `causal_review_io.review_path_index`: the same places in
the same order with the same newest-wins rule as `resolve_review_path`, from a few listings. Review
fingerprints are kept between passes until the file changes. Verified against the per-video
lookup before deploying: identical manifests and features, and the same review for every
sampled video.

Note: the "beside the canonical video" place in `resolve_review_path` looks for
`Analyzed/<cohort>/<video>.mp4`, so it never resolves when the filing rules put a video one level
deeper (`Analyzed/<grant>/<cohort>/`), and encoded ASPA names fail it outright -- so reviews are
found in the triage bundle or the durable store. Kept as is (the index follows the same rule);
worth a look.

Tests: `tests/test_version_scan_from_listings.py`.

## a shared video another node took costs no work slot

Every GPU node registers every video it sees in the shared singles folder ('validated').
When another node takes one first, the file is gone; the adopt handler found that out and
set the row aside -- one row per work cycle. Once nodes shared what they cut (keep 2, share
the rest), that became routine: a node could spend many cycles in a row on it while
recordings waited to be cut. Now, before choosing, the node lists the places the
handler takes a video from -- its own claim folder, its local Processing and DLC queue, the
top of the shared folder -- and sets aside, in one pass, every 'validated' row whose file is
in none of them (unresolvable, "gone from the shared singles folder", re-driven if the file
comes back), exactly as the handler would. A row whose file IS in the shared folder is offered
whatever its recorded path says (`DLCOrchestrator._split_gone_singles`). With no shared folder
configured, every row is offered as before.

## the collage-retirement check finds its facts from listings

`collage_provenance.build_complete_stems` (which offspring are truly done, so their collage can be
retired) read every processing manifest in Analyzed every run and looked each offspring's
review up separately: many minutes on a slow share, while the processing node's
work loop waited. One walk now collects every live manifest and features file with its modified
time from the listing (`analyzed_tree.iter_file_entries`, same files and rules as `iter_files`);
manifests are re-read only when they changed (kept for the life of the process); reviews come
from `causal_review_io.review_path_index`. Same answers. Tests: `tests/test_retirement_from_listings.py`.

**the version scan remembers older reviews' dates.** For a video whose
manifest predates the `applied_review` fingerprint, the scan compares the review's in-file
`reviewed_at` with the manifest's `created_at`, and it opened the review on every pass to read
that one field, which took about half of a warm pass. The value is now kept until the review
file changes (same key as the fingerprints: path, size, modified time); a failed read is never
kept. A warm pass now reads no review files; what remains is the folder listings.

## where is each session of a list (coverage report)

`mousereach-session-coverage --sessions-file <list>` (until the command is installed on a
machine: `python -m mousereach.watcher.coverage --sessions-file <list>`) places every listed
session in exactly one stage, from shared storage only: analysed, in review, review parked, the
shared record's state (waiting to be posed / being posed / posed, waiting for analysis / being
analysed / needs attention), the files in the shared singles and posed folders, or the
recording's own state (waiting to be cut / being cut / cut). A session with no recording in the
intake is "not imported". It writes `<list>.coverage.json` beside the list (counts by stage and
each session's stage) and prints the counts. Read-only. WHY: once a list's recordings are
imported its sessions spread across the pipeline, and nothing said how far the list had got
without asking every machine. Tests: `tests/test_session_coverage.py`.

It waits up to 10 minutes for the shared record to be readable (a shorter wait could be exceeded by a scheduled run, which would fail with "database is locked": on a slow share an ordinary
write can hold the file for minutes). A once-a-day report has no reason to give up sooner.

### the filing time means "filed now"

A row's filing time (`archived_at`) is set only while the video is filed: state 'archived',
'outdated' or 'crystallized' (`db.FILED_STATES`). Whatever takes a video out of the filed state --
a route to a review queue (`mousereach-route-to-queue`, the version scan's mislabel divert, an
escalation), a re-run, a re-pose, retiring the row to 'unresolvable', a failure, a person's reset or
forced state -- moves the time into `previously_filed_at` and clears `archived_at` in the same
write (`WatcherDB._filing_time_defaults` / `_filing_time_sql`, which every state change passes
through). Filing again sets a new `archived_at`; `previously_filed_at` keeps the earlier one.
Marking a filed video outdated, un-marking it, and locking or unlocking it for a publication are
not new filings and keep the time (they do not stamp "now" when the row goes back to 'archived').

So a count of "filed videos" may read `archived_at`; the watcher's decisions that need "this video
has been filed" (a kinematics-only re-run, putting a failed re-run back to 'archived' with its
filing time, never starting a filed video over from a new cut, never finalizing over filed
results, whether a new pose may be asked for) read `db.last_filed_at` -- `archived_at`, else
`previously_filed_at`. WHY: if `archived_at` were never cleared, rows would read as filed with nothing filed: videos moved out of Analyzed into triage (and some since escalated), re-posed videos whose re-run is held in triage, and retired rows whose files went to manual corrections.

Rows written before the rule can be corrected with the tool's own command:
`python -m mousereach.watcher.filing_time` (lists them) and `... --apply` (moves each one's time
into `previously_filed_at`, writes a `filing_time` line to its processing log; no file moved, no
review bundle touched, `updated_at` unchanged; a second run finds nothing). It uses the database's
write lock like any state change. `watcher_central.db` does not carry the new column (it does not
carry several local columns); the processing-log line travels with the video's next export.

Answering a video that was moved into triage this way files it normally: the return scan returns
it when every flagged pellet is answered, its run resumes after the outcomes (its outputs carry
the declared or a compatible version, so nothing is re-cut), the checks run, and it is filed
again with a new filing time. Tests: `tests/test_filing_time_means_filed_now.py` (one per path).

### an answer naming a reach outside its pellet sends the video to re-segmentation

A person's answer whose causal reach lies wholly outside the frames of the pellet it was given
for, on the current cuts (`causal_review_io.reach_outside_answers`), now routes the video to the
re-segmentation queue (deep review): the review gate returns DEEP_REVIEW with a reason starting
"segmentation: a reviewer's answer names a causal reach outside its pellet's frames", and the
return scan diverts a triage bundle holding such an answer with the same reason (the route a
"this segment is really pellet N" statement takes). The review window records such an
answer instead of refusing it. Settled by a person's cuts saved or confirmed after the answer;
answers a re-cut could not place (kept on record, asked again), or replaced by a newer answer
on that pellet, do not count. Before,
the matching dropped the answer without a word (the pellet stayed open in triage, or the results
step refused the video). Tests: `tests/test_reach_outside_goes_to_resegmentation.py`. See
REVIEW_TOOLS.md, "A reach outside its pellet sends the video to re-segmentation".

### a session list may name any project's animals

A session list (read by this report, by the work order's `session_list` selector, and by
`mousereach-aspa-import-collages --sessions-file`) may name an animal two ways: in pipeline form
(`{letters}{cohort:2d}{subject:2d}`, any project, kept as written) or in the ASPA lab form (one
letter + subject number, `J11`), which is encoded (`ASPA1011`). A line that is neither is listed
as "not a session name" and the rest of the list is still read. Accepting only the ASPA forms would let a pipeline id of any other project reach the ASPA encoder, which would raise, and the whole report would stop with "unrecognised ASPA animal id" (the scheduled coverage run then failed
every day, and the work order silently treated that list as empty). Tests:
`tests/test_aspa_import_by_sessions.py`.

**It reads a local copy, never the record in place.** The 10-minute wait could run out when something holds the record for longer, and waiting longer would only move the limit, so the report copies the record to a temporary
local file and reads that; a file copy is not blocked by the database's locks, and a long read
can no longer hold up the watchers' writes either. The copy is trusted only when it was taken
between two writes: the record commits through a rollback journal, so a write in progress
always has a `watcher_central.db-journal` file beside it, and every finished write raises a
counter in the file's header. A copy taken with no journal present and the same counter before
and after is accepted; otherwise the report waits 30 s and copies again, up to 20 times (10
minutes). If every try met a write, it stops with "could not take a settled copy ... it was being
written to every time", and that line appears wherever the report's output is logged.
The temporary copy is deleted when the report finishes. Tests: `tests/test_session_coverage.py` (a copy between writes, none
while a write is under way, a copy a write overtook is taken again).

**A pose that was handed on is not reported as analysed.** The shared record has two
tables, and the word `archived` means different things in them. In `videos` (a copy of a node's
row made when that node files a video into Analyzed) it means filed. In `pipeline_videos` (the
live record every node writes) a posing node -- a GPU PC -- writes `archived`
when it hands the finished pose on to the posed folder; nothing has been analysed yet. Reading both as "analysed" would count a posed video waiting for (or in) analysis as done, so an `archived` from `pipeline_videos` is placed by where the pose actually is: a processing
node's claim in `Posed/.claims/<video>.claimed` -> "taken in for analysis"; the video in `Posed`
-> "posed, waiting for analysis"; neither, and not in review or Analyzed -> "handed on; not in
Posed, review or Analyzed" (a stage worth a person's look). The stored word is unchanged:
recovery relies on it to stop a second pose of the same video. Test:
`test_a_pose_hand_on_is_never_reported_as_analysed`.

## a GPU node retries the shared-record writes that failed

A GPU node writes each video's state to the shared record (`watcher_central.db`,
`pipeline_videos`) as it cuts, poses and hands it off. Those writes were best-effort: a failure
(the shared database locked) was logged at DEBUG and dropped, and the record fell behind for good --
all of a collage's singles could exist while only some of them were on record. Other nodes read that record before cutting a collage, so a missing child is a collage
another node may cut and pose again. Now `DLCOrchestrator._sync_to_connectome` keeps the latest
failed state of each video and retries it at the start of every scan; a newer successful write
for the same video drops it, and a retry never replaces a row updated since the original attempt
(`PipelineCoordinator.sync_video_state_unless_newer`, stamped with the attempt time). At startup
the node puts on record every video it has that the record lacks entirely, never touching an
existing row. The fill writes in batches (`insert_video_states_if_absent`, one transaction per
200 rows: one connection per row opened the shared file hundreds of times in seconds and hit
"unable to open database file"), and a fill the record interrupts is finished by a later scan, at most every
10 minutes (`_finish_shared_record_fill`), instead of waiting for the next restart. Tests:
`tests/test_shared_record_writes_retried.py`.

## work-order selectors take ASPA lab ids

An ASPA video carries an encoded id (ASPA0401); the lab names the animal D01. Session lists
already accepted either spelling, but an `animal_id` or `session` selector in the work order
written with the lab id matched nothing. `work_priority.field_labels` now adds
the lab spelling of every encoded ASPA id (`mousereach.aspa.identity`); other ids are
unchanged. Tests: `tests/test_work_priority.py` (TestAspaLabIds).

## a collage with a slot ffmpeg could not cut is not "cropped"

A GPU node cutting a collage skipped any slot ffmpeg failed on and then recorded the collage
`cropped` anyway -- "0 singles" when every slot failed -- so nothing ever retried it, and the
sessions of the failed slots were lost (a collage could have every slot fail in the same
instant); found when a census of every collage was checked against every single-animal row. Now
(`DLCOrchestrator._process_collage`) a failed slot fails the collage through the ordinary
failure path: its row says `failed` with each failed slot and ffmpeg's message, the working
copies are cleaned up, the singles that were cut stay queued, and the shared claim is kept
while this node carries any of them. A failed collage whose file is still in the intake is
retried (`state.py`, up to `max_retries`), and a retry skips children that already exist. The
cropper now runs ffmpeg through `subprocess` and keeps the tail of its error output in the
slot's error (it used `os.system`, so the message went to a console nobody reads), and
removes any partial file a failed run left. Tests: `tests/test_gpu_node_guards_orchestrator.py`,
`tests/test_cropper_ffmpeg_errors.py`.

## a re-run that finds no pose does not fail the video

When the server re-runs an outdated video and finds no pose -- not on the row, not in
staging, not in Analyzed -- it does not mark the video failed, for example when the bench-disagreement router has moved its bundle, pose included, into triage: a missing pose is not a scientific outcome. `ProcessingOrchestrator._no_pose_for_reprocess` (1) puts the video in a review queue's state when its bundle there holds the pose; (2) when
its video is in Analyzed, sets `reprocess_scope` to `full` and logs a 'skipped' reprocess step --
the row stays `outdated`, and the next version scan publishes a re-pose request that a GPU node
serves; (3) only when no video can be found either, marks it failed with "no pose and no video
found". Tests: `tests/test_no_pose_reprocess.py`.

## the version scan keeps what it has read across restarts

The version scan's three caches -- each manifest it parsed, each review's fingerprint, and each
older review's reviewed_at -- lived only in memory, so the first scan after every watcher start
read all of them again over the share, many minutes on a slow share, while the work loop waited. They are
now written after each scan to `version_scan_cache.json` in the machine's own processing root
(local disk, never the share; each machine's scanner keeps its own) and read back when the
watcher starts (`ReprocessingScanner(cache_path=...)`, `reprocessor.local_cache_path`). Nothing
in it is trusted blindly: a manifest is used only while its modified time is unchanged, a review
entry only while its path, size and modified time are unchanged, exactly as within one run. Only
entries for files the scan just saw are written back, so videos that left the archive leave the
file. A missing, damaged or older-format file only means a cold first scan; deleting it is always
safe. The by-hand `mousereach-version-check` keeps its caches in memory only. Tests:
`tests/test_version_scan_cache_on_disk.py`.

## a watcher restart no longer costs an hour, and the stop flag works inside the scans

**What was wrong.** After every start the processing server's watcher spent about an hour in its
first cycle, doing nothing else, and ignored `watcher_stop.flag` meanwhile (the flag was read only
at the top of a cycle). The hour was: the review return reading every bundle of the triage queue
over the share (thousands of bundles, about a second each), because the verdict worked out for a
bundle was kept in memory only; the comparison of every filed outcomes file with the hand scores
(about 16 minutes, on its own thread, once per start), for the same reason; and, to a lesser
degree, the version scan, the posed-folder intake and the posed-claim sweep.

**What a start does now** (processing server; the first cycle's steps in order: put back
interrupted work, version scan, posed-claim sweep, intake of newly posed videos, review return):

* **The review return keeps what it read of each triage bundle** in
  `review_status_cache.json`, in the machine's own processing root beside
  `version_scan_cache.json` (local disk, never the share). Per bundle it holds the verdict
  (`TriageStatus`: which pellets were asked, which are answered, whether the cuts are in doubt,
  and so on) and, for a bundle that is not held over its hand scores, the fact that its outcomes
  file said so.
* **When a kept verdict is used.** Only if the files it was worked out from are provably the same
  as now. The key is: the listing of the bundle (every entry's name, size and modified time); the
  ground-truth file's path, size and modified time; **every place a copy of the video's review can
  be** (the bundle, the same-named bundle in the other queue, the video's filed folder, the
  durable copy: path, size and modified time, or "no file"); and whether the tray type is one that
  is never answered. The key is stored as one SHA-256 fingerprint per bundle. In memory, while the
  watcher runs, the cheaper key of before is used (the listing, the ground truth and the durable
  copy); the stricter one is the price of trusting a file after a restart, when a review may have
  been saved while nothing watched.
* **The rules count too.** A verdict is the result of rules, not a fact read from a file. The file
  carries a stamp of the code that decides it and of the file format. The stamp covers every
  function, class and constant of `triage_status.py`, `causal_review_io.py` and `bundle_media.py`
  that a status can reach (found from the names each piece of code uses, so it takes in too much
  rather than too little; for the hand-score fact, the two small functions that read it). A change
  to what such code does -- or to its docstring -- changes the stamp, and after that deploy nothing
  in the file is used and every bundle is read once. A change to the rest of those busy files (the
  review window's saving, the session flags), a comment, spacing or the order of definitions keeps
  the file. On master's last 60 days, 33 commits changed the code a status reaches (69 touched the
  three files); each of them would have cost one full first scan, which is right: the rules had
  changed.
* **What is never kept.** A verdict worked out while an input could not be read (a file that was
  there but did not parse, or a share that did not answer) -- the read counts as "absent", which is
  right for acting now and wrong to remember -- and a verdict that would not read back from the file
  exactly as it is (a value in a bundle's files of another kind than the code expects). Both are
  used for the scan as before, and read again at the next start.
* **Kept entries age out.** Size and modified time cannot see a file replaced by other content of
  the same size with its modified time put back; a restart used to heal that, the file on disk
  would not. So each entry (a bundle's status, its hand-score fact, a filed outcomes file's
  verdict) carries the time it was last read in full and is trusted for under 3 days from then:
  3 days less up to a day taken from a hash of the bundle's (or file's) name, so a queue read in
  one first scan does not all expire in one pass. An older entry is read in full again.
* **A bundle that is new, changed, or whose entry does not read back whole is read in full**,
  exactly as without the file. A missing, damaged or foreign file is one log line ("status cache
  ... not used" or "no status cache ... yet") and a full scan; it is rewritten whole afterwards.
  Deleting the file is always safe.
* **The file does not grow.** At the end of a scan that saw the whole queue, entries for bundles
  that are no longer in the triage queue are dropped (not when the queue folder could not be
  listed: a share that does not answer looks like an empty folder). Written atomically
  (`pipeline.fsutil.write_json_atomic`), at the end of a scan that changed it, and every two
  minutes during a long first scan, so a stop part-way keeps what was read.
* **The comparison of filed videos with their hand scores keeps what each filed outcomes file
  says** (`filed_hand_scores_cache.json`, same folder): the file's kept verdict and read time, by
  path, size and modified time -- what the file says, never the comparison. The comparison with the
  hand scores is made afresh on every run from those facts and the scores as they are now, so a
  changed sheet is always seen. A file that could not be read is not written to the cache file;
  the cache file holds only files the last complete walk saw.
* **What a restart still reads.** One listing of every queue bundle, a handful of stats per
  bundle (its review copies, the durable copy), the version scan's listings, the posed folder's
  listing. The re-segmentation queue is not cached: each of its bundles is listed and looked at
  for its clear marker, and the quality re-check of the held ones reads a routing file per bundle,
  bounded to 30 s per scan as before.

**The stop flag** (`watcher_stop.flag`) is looked at inside the long steps, between their items and
never inside one, so a stop is seen within the time one item takes (about a second for a review
bundle) and no item is left half done: between two bundles in the review return (both queues);
between two videos in the version scan (both of its loops) and in the posed-folder intake; between
two claims in the posed-claim sweep; between two files in the filed hand-score walk; and between
the steps of the scan phase. A scan that was stopped does no queue-wide upkeep (no pruning of the
caches, no repair of unfinished routes) and writes nothing worked out from a part of the data
(the list of filed videos with no manifest is not rewritten from a partly done version scan).
After the scans the main loop looks at the flag once more before it picks a work item, and again right
after the pick (the pick asks the shared drive) before the item is started, so a stop
asked for during them starts nothing new; the watcher then leaves through its normal path
("Stop requested ... exiting", clean-up, exit). A work item already running still runs to its end
first, as before: a pose is never thrown away to stop. What a stopped scan did not reach is reached
by the next start (the claim sweep and the intake start from the folder as it is; the version scan
has kept what it read).

**Rolling out.** The change is under `src/mousereach/watcher/`, so every machine needs the
stop-flag restart. Which code a graphics-card machine (`DLCOrchestrator`) runs of it, settled by
class: `BaseOrchestrator.run` -- one more look at the flag after the scans, before a work item is
started -- on every such machine; `_maybe_review_reprocess_scan` and `ReprocessingScanner.scan`
(the stop question) only on one with `also_process` on, the only kind that runs the version scan.
`causal_review_io.review_copies` (now reading the places `review_copy_paths` lists, the same
places) and the optional arguments of `triage_status` and `gt_resolved_segments` are loaded by the
gate on such a machine, with unchanged behaviour. The review return, the posed-folder intake, the
claim sweep, the hand-score walk and both caches are processing-server code, never reached from
`DLCOrchestrator`. Steps that are still not interruptible, so the stop can wait for them: the
archive listing and review index the version scan builds first, the start-up put-back of
interrupted work, the ground-truth index built once per start (on the processing folder, local
disk), and a single bundle's return.

Tests: `tests/test_review_status_cache_on_disk.py`, `tests/test_filed_hand_scores_cache_on_disk.py`,
`tests/test_stop_flag_inside_long_scans.py`.

## the processing watcher works through ready items between scans

**What was wrong.** The loop ran its whole scan phase before every single work
item. On a processing node with a backlog (measured over 98 minutes: 22.5 videos
an hour) 62% of the time went to scans, 31% to filing to the shared drive and
under 5% to the videos' own steps. The scan phase has a fixed floor of about 11
seconds (re-pose adoption, posed discovery and the misfiled-singles check, on a
posed folder of many thousands of entries) plus the review-return pass (41 to
180 seconds). A video that ends filed took two cycles: the first ran its steps
and left the video 'processed', the second (the filing is first in the pick order)
filed it, each after its own scan.

**What changed.** After a scan, `BaseOrchestrator.run` does the first item and
then `_drain_ready_work` goes on with the items that are ready, one after another,
without a scan in between. Every item takes the path the first one takes
(`_get_next_work_item`, then `_run_work_item`: `_begin_work`, `_dispatch_guarded`,
`_end_work`), so the pick order, the priority and every guard in the handlers are
unchanged. Before every pick the drain asks what the top of the loop asks: the
stop flag, the shared drive, the pause. It ends, and the loop goes on as it always
did (scan, or the stop, or the pause), when:

  * no item is ready;
  * `watcher.drain_seconds` (default 300) have passed since the scan ended. An item
    running at that moment is finished, never cut off, so a drain can overrun by
    one item (a filing is up to two minutes). The scan therefore comes round at
    least every drain_seconds plus one item while there is work, and exactly as
    often as before when there is none;
  * the stop flag or the pause flag is seen (checked before every pick and again
    right before the picked item starts, with the checks added for the fast
    restart), or the shared drive stops answering;
  * the pick is an item this cycle has already done (same type, same id): its
    handler returned without moving the row on. The old loop met such a row again
    only after a scan; so the drain ends there and the scan comes round;
  * an item accomplishes nothing (its handler returns False: it failed, or was put
    back after a shared-drive outage). The loop then waits `poll_interval_seconds`
    and scans, exactly as it did after a failed first item. An exception leaves
    through the loop's own handler (log, five seconds, next cycle with a scan).

`watcher.drain_seconds` 0 is the old loop, one item per scan; the most it can be
is 900 seconds. **Reading it from the log:** at start the watcher says once
`Drain: up to 300 s of ready work between scans` or `Drain: off` (a graphics-card
node says off). Each drain that did something, or ended for any reason but "nothing
left", writes `Drain: N more item(s) in S s without a scan between (items I s,
picking P s); ended because <reason>.` with its own timing; the per-cycle timing
line still describes the first item only. The reasons: `no item was ready`, `the
time budget (N s) was used up`, `a stop was requested`, `the watcher is paused`,
`the shared drive is unavailable`, `an item returned False (it accomplished
nothing)`, `an item raised an exception`, `a row already run was picked again
(<type> <id>)`, `the watcher is shutting down`.

**A filed video, both halves.** The second cycle of a filed video only picked the
video up again as 'processed' and filed it. In a drain that is the next pick, by
the same pick order (filing comes first), through the same handler; only the scan
between the two halves is gone. Nothing was special-cased.

**Only the processing role.** `BaseOrchestrator._drain_budget_seconds` says 0 and
only `ProcessingOrchestrator` overrides it, so a graphics-card node
(`DLCOrchestrator`, mode `dlc_pc`, with or without `also_process`) runs one item
per cycle as before: one of its items is a pose of many minutes, and its scan
(claims, recording pause, hand-offs) must come round between poses. The
processing half of a single machine (mode `standalone`) is a
`ProcessingOrchestrator` and drains; its posing half does not.

**What a later scan means, step by step** (each runs in the scan phase, so each
now waits up to drain_seconds plus one item longer; nothing is skipped and none of their own intervals changed):

  * review return (finished reviews, taken back into Processing): picked up up to
    5 minutes later than before; its own pace of "not within 120 s of the end of
    the last pass" is unchanged and now always holds. A reviewer is not waiting on
    it: the video has left the queue only when it is taken back. It also takes
    back a bounded number of bundles per queue per scan (see "the review return's
    budget is time, not only a count"), so a large number of finished reviews
    comes back in steps per queue per scan, and
    scans are now further apart, so a large batch of cleared reviews takes longer
    to be taken back than it did while the loop scanned before every item. Videos
    already waiting in Processing are not held up by it.
  * posed discovery (new posed videos become rows) and re-pose adoption: new
    recordings are registered up to 5 minutes later. Videos already registered
    ('dlc_complete') are still taken in during the drain, under
    `max_local_pending`, so the supply does not stop.
  * posed claim sweep (every 600 s of wall clock), parked re-pose leftovers
    (hourly), misfiled singles (a video must have sat 30 minutes), shared-record
    re-send (30 minutes), collage retirement (3 hours), collage index (10 minutes)
    and the filed hand-score recheck: all paced by the clock, not by the cycle;
    they run at the first scan after they are due, at most one budget later.
  * the version scan (every 30 minutes, before the scan phase) and, on a machine
    with a recording outbox, the sending of recordings (`_maybe_send_recordings`,
    also before the scan, a graphics-card PC's step): the same, one budget later at
    most. A machine that sends recordings is a graphics-card PC, which does not
    drain, so its sending is not delayed at all.
  * the priority order is not a scan step: the lab's order is re-read at most
    every 60 seconds (`PRIORITY_REREAD_S`) and the priority animal file at every
    pick, so a changed priority takes effect inside a drain.
  * claims and heartbeats: the processing role keeps no claim alive in its scan
    (the heartbeat of single-video claims and of re-pose requests is the graphics-
    card role's). What other machines read from a processing node is its status
    report (`node_status`: shown as not running after 90 minutes of silence; a
    claim of its is broken by another node only after 3 hours, `claim_marker.
    GONE_AFTER_S`), which `_begin_work` writes at the start of every item, drain
    items included. A 5 minute scan gap changes nothing there. The stop watchdog's
    "the loop is still coming round" stamp is renewed at every item of a drain.

**Rolling out.** The change is under `src/mousereach/watcher/` and `config.py`, so
the server needs the stop-flag restart, which costs the first pass after a start
(see the first-pass note) once. GPU PCs: `BaseOrchestrator.run` is code their
watcher has loaded, but with a budget of 0 it takes the same turns, so a stop-flag
restart at the next update is enough; nothing else of the change is reached
there. No version in `pipeline_versions.json` changes: no step's output is
different, only when scans run.

Tests: `tests/test_watcher_drains_ready_work.py` (same order and end state as N
single cycles, the budget, stop flag, pause, a failing and a raising item, setting
0, a `dlc_pc` node unchanged, a synthetic run: 400 items, 1 s a step, 10 s a scan:
4410 s and 401 scans before, 420 s and 2 scans after).

## pipeline lanes

**What it is.** `watcher.pipeline_lanes` N (or "auto", the value when absent:
section "automatic lanes") lets the processing
watcher's drain run up to N videos at once through the pipeline steps and filing.
With 1 nothing changes: the drain is the one above, item by item, in the watcher's
own process. With N > 1 the 'pipeline' and 'archive' items (the first item of a
cycle and every item of its drain) go to N worker processes, the lanes, each
running one video at a time with the watcher's own item code
(`_run_work_item`, `_dispatch_guarded`, the same handlers). The design, and why
each part is where it is, is in the docstring of `src/mousereach/watcher/lanes.py`.

**Processes, not threads.** The steps are mostly Python and numpy on the CPU, so
threads would wait on each other for the interpreter lock; and the steps keep
module state written for one video at a time in a process (the outcome detector's
cached open video, model caches). A lane is started once with the `spawn` method
and kept for the watcher's life.

**What stays in the watcher itself, one at a time.** The scan phase, intake
(the gate `max_local_pending` and its count are unchanged; a video a lane holds
still counts as 'processing'), re-runs of filed videos ('reprocess'), the review
return, the pick order and priority, the node status report, the attention
lists, and the log file (a lane sends its records to the watcher's handlers
through a queue). Only the watcher picks; a video a lane holds is left out of
every pick (`_held_by_lanes`), so no video is ever in two lanes. A drain waits
for every lane to finish before it ends, so a scan never runs beside a lane.
`mousereach-watch --once` and the GUI's run-once pass stay one at a time.
A chosen list is the one by-hand run that uses lanes (below).

**The rules of the drain are the same.** Before every pick: the shutdown, the
budget, the stop flag, the shared drive, the pause; right before an item starts:
the pause and the stop flag again. A stop is seen within a second or so; the
items the lanes already have are finished, and nothing new starts. The wait for
them is limited: a lane still busy 10 minutes after the stop (`lanes.STOP_WAIT_S`;
well above the longest live item -- a filing can take several minutes -- so a
stop never cuts a filing or a route off part-way) is taken to be hung, its process is ended (WARNING
line naming the lanes) and its video put back as after a lane that dies (below),
without counting towards "died twice". Before, one hung lane held a stopped
watcher for ever. An item that accomplishes nothing or raises ends the picking and asks
for the loop's back-off, as before (an exception inside a lane is logged with
its traceback and counts as "raised").

**A lane that dies.** The watcher notices within a second or two, logs an ERROR
naming the lane, its exit code and the video, and puts the video back as
startup recovery would (a filing in hand back to 'processed'; a video in
'processing' stays there). It is left out of the rest of that drain; a second
death in a row on the same video marks it failed, so the failed-video retry
takes it after its wait -- except a filing, which stays 'processed' and waits
out the filing back-off (the failed retry would run the analysis again on a
half-filed video). A finished item clears the count. The other lanes go on; a new lane is started for the next item.
The drain's line says `N lane(s) ended unexpectedly`. A lane ends with the
watcher process (it watches its parent), so no lane outlives a stopped watcher.
If no lane can even start, lanes are switched off until the next restart, said
as an ERROR (`lanes are OFF`), and every item runs in the watcher as with 1.

**Shared files.** The local watcher database: one connection per lane, each
row written by the lane holding its video. The shared central database and the
version index: SQLite with a busy timeout, short writes by video.
`pipeline_index.json` (written by several steps, review windows and the
scanner): a save used to write its whole copy back through one fixed temp name,
so concurrent writers lost each other's entries and failed on the temp file
(seen as `[Index] Failed to save` in a laned run); a save now takes
`pipeline_index.json.lock`, re-reads the file, puts in only the entries its copy
changed, and replaces the file in one step (`PipelineIndex.save`; a full
rebuild uses `start_over`). A save waits at most 10 s for the lock, breaks a
lock older than 2 minutes (its holder died; a save holds it well under a
second), and retries the swap only briefly while it holds the lock, so a saver
that may not replace the file, or a reader holding it open, never keeps the
other savers -- review windows included -- waiting. A save that fails is a
WARNING in the log. The
local notes `pipeline_versions.last_good.json` and `shared_drive_origin.json`
are replaced in one step. The outcome detector's open video is closed after
every item, because the video may be filed next by another process and Windows
refuses to move a file another process holds open.

**Reading it from the log.** At start: `Pipeline lanes: up to N video(s) at once
through the pipeline and filing, each in its own process`, then one
`Pipeline lane K started (process P)` per lane. Each drain line ends with
`Lanes: N, at most M at once`. Nothing is added with 1 lane.

**Measured.** 16 filed videos' pose files and videos, copied to a scratch
processing root and run through the real pipeline by a real
ProcessingOrchestrator (local disk, Idle priority, other jobs on the machine):

| lanes | wall time | per pipeline item (mean, max) | videos an hour while draining |
|---|---|---|---|
| 1 | 115.7 s | 6.9 s, 26.1 s | about 500 |
| 2 | 86.4 s | 10.2 s, 44.4 s | about 670 (1.3x) |
| 4 | 63.9 s | 13.8 s, 55.9 s | about 900 (1.8x) |
| 8 | 51.0 s | 13.3 s, 41.7 s | about 1130 (2.3x) |

An item gets slower as lanes are added (outcome detection already uses several
cores through OpenCV and numpy), so lanes give less than N times. The files
written (Analyzed, the review queues, Processing) and every video's end state
were the same as a serial run's, except for what differs between two serial
runs too (times, row ids, one ruler measurement) and the pipeline index (the
fault fixed above).

**What limits a server's videos an hour.** Its log shows a cycle made of a scan
(mostly the review return and the posed claims, plus the collage retirement when
it is due) and a drain that ends on its budget (`drain_seconds`; the filing and
the routing wait on the shared drive, so an item takes seconds to tens of
seconds live). How much of the time the watcher works on videos is the drain's
share of the cycle: the longer the scan, the smaller it is, and a larger
`drain_seconds` raises it. Lanes shorten only the drain's items: they raise the
work done inside a drain about 1.5 to 2 times when enough videos are waiting (a
re-run batch, review returns). For new recordings the intake gate keeps at most
`max_local_pending` of its own videos in 'processing' (re-runs and review returns
are not counted, section "the intake limit counts only intake"), so more than 3
or 4 lanes add little there. The scan itself, mostly the review return, is the larger limit when the
review queues are large; it is not changed by lanes. Draining until no video is
waiting would remove the budget but also delay the review return and posed
discovery for as long as a batch lasts, so it is not built; moving the review
return off the cycle (its own thread or its own pace) would be the larger gain.

**Rolling out.** Code under `src/mousereach/watcher/`, `src/mousereach/index/`
and `config.py`: the server needs the stop-flag restart. GPU PCs never reach it
(their drain budget is 0). No version in `pipeline_versions.json` changes: no
step's output is different.

Tests: `tests/test_watcher_pipeline_lanes.py` (1 lane is today's drain; the same
files and states serially and with 3 lanes; no video in two lanes at once; a held
video is never picked; a stop during a laned drain; a lane that dies; lanes that
cannot start) and `tests/test_pipeline_index_merges_concurrent_saves.py`.

### Chosen videos in lanes

**Run chosen videos...** and `mousereach-run-videos` run a chosen list through
the same lanes (`watcher/run_one.py`, `_run_in_lanes`; no watcher may be
running, as before). How many at once: the box beside the button, or
`--lanes N` (1 to 16); both start at `watcher.pipeline_lanes`. With 1, or with a
single video, they run one after another in the run's own process.

- The run takes the one-watcher lock once. For each video, when a lane is free,
  it does itself what stays with the watcher: the refusals, taking back a
  finished review, posing (single machine), intake. A recording is cut before
  the run starts. Only the 'pipeline' and 'archive' steps of the chosen videos
  go to a lane; the watcher's queue is never picked from.
- A video that is started is filed before the next one is begun. Each ends with
  the same line as one at a time; one refused, failed or held does not stop the
  others. A video named twice is run once. Progress lines start with the video.
- A stop flag, a pause or the shared drive going away: nothing new starts, the
  steps in hand finish (at most `lanes.STOP_WAIT_S`, then the lane is ended and
  its video put back). Ctrl+C in a console does the same; a second Ctrl+C ends
  the steps in hand and puts their videos back.
- A lane that dies: its video is put back as under the watcher and shown as
  [FAIL]; it is not tried again in that run. If no lane can start, every video
  runs one after another.
- `mousereach-rerun-from-segmentation` still runs its videos one at a time.

Tests: `tests/test_run_chosen_videos_in_lanes.py`.

## the intake limit counts only intake

**What it is.** The processing server takes a newly posed video in only while fewer
than `watcher.max_local_pending` (default 2) videos count against the limit
(`_counts_against_intake`). A video in 'processing' counts when intake brought it
in and it waits for the pipeline. It does not count when:

  * it is held for its hand scores, or its route into a review queue was refused
    (both as before: analysed already, waiting for something else);
  * its row has a `resume_stage`: it was taken back from a review queue
    (review return) or ordered re-run from a step (`mousereach-rerun-from-segmentation`);
  * its row has a `reprocess_scope`: a filed video's re-run.

**Why.** Those videos reach 'processing' through the review return, a person's
command or the re-run step, never through intake, but they used to fill the two
slots exactly as new recordings do. A batch of ordered re-runs or finished reviews
then held every new recording back at the gate until the batch was done, whatever
the work order said: the order ranks only the videos already in the pipeline pool,
and a new recording never reached that pool. Now new recordings are taken in beside
such a batch (at most `max_local_pending` of them waiting at a time, as before) and
the work order decides which runs first.

**What does not change.** On a node with none of these rows the count, and so
intake, is exactly what it was. Re-runs and review returns were never held by the
gate, so nothing changes for them; the gate log line ("N video(s) already waiting
here for the pipeline") now counts only intake's own videos.

Tests: `tests/test_intake_gate_counts_only_intake.py`.

## a failed video's retry starts when the item starts, not when it is picked

**What it is.** The failed-video retry picks a 'failed' row whose wait is over and
which has retries left. Picking it writes nothing: the row stays 'failed' and the
pick carries a note. The row is set to 'processing', and the "retry started" line
is written to the processing log and the watcher log, only when the item really
starts (`_start_picked_item`, called by `_run_work_item`, by the laned drain just
before it hands the item to a lane, and by the one-pass drain).

**Why.** The work loop asks the stop flag and the pause once more after the pick,
and an item not started then must stay as it was. Set to 'processing' at the pick,
a retry picked just before a stop or a recording pause looked like a video waiting
for the pipeline: it was not run, but its row was changed and stayed so until the
next start, holding an intake slot.

**What does not change.** Which row is retried, when, and how many times. A retry
picked and not started is simply picked again next time, with the same attempt
number.

Tests: `tests/test_failed_retry_starts_when_the_item_starts.py`.

## a failed video with no files here is taken in again

**What it is.** A video can fail for a machine reason before or while the processing
server takes it in: its pose is not in the processing folder ("DLC h5 not found"),
or an error is raised during the copy. Its video and pose are then not on this
disk, so the failed-video retry (`_failed_retry_due`, which runs only from local
files) never picked it up, and it stayed 'failed' for good while its posed copy
sat in the posed folder. Now the posed-folder scan (`state.discover_dlc_staged`)
puts such a row back to 'dlc_complete', where intake takes it in like a new video,
when `ProcessingOrchestrator._failed_intake_due` holds:

  * it has a try left: `error_count` below `watcher.max_retries` (3);
  * its wait is over (below);
  * its video and pose are in the posed folder, and they are NOT runnable in the
    processing folder (otherwise the failed-video retry runs it from there);
  * it is a first pass: never filed, not a filed video's re-run
    (`reprocess_scope`), not back from review or ordered re-run (`resume_stage`),
    not analysed already (`processing_completed_at`), not routed to a review
    queue in this round (`held_at_step`). Those rows can carry a person's work in
    the processing folder; a fresh intake is not for them;
  * the shared drive does not say the video is held or filed
    (`locate.held_or_filed_on_share`, the question the scan asks before it
    registers a posed video it has no row for): no bundle of it in a review queue
    or being routed into one, no filed manifest. A route into a queue that failed
    after the files had moved leaves exactly such a row ('failed', nothing here, the
    posed copy still there, the bundle in the queue); it stays 'failed' and the log
    says once per run why it is not taken in.

`error_count` is kept, so every try counts against the same limit. The watcher log
says "failed with no files on this machine (...); its posed files are here, so it
is taken in again (automatic try N)" and the processing log gets an 'intake' /
'retry' row. Only the processing role does this; on a GPU node the scan leaves
failed rows alone.

**The wait grows.** Every automatic try after a machine-reason failure -- the
failed-video retry, the new intake try above, and a parked intake whose copy failed
(`_intake_copy_retry_due`) -- waits `db.retry_wait_seconds(error_count)`: one hour
after the first failure, two after the second, four after the third, at most
`db.RETRY_WAIT_CAP_S` (8 hours). A cause that clears by itself is gone by the first
try, as before; a lasting one (a full disk, the share away for the night) gets the
few tries spread over hours instead of spent in three. Not a setting.

**What a person sees.** After the last try the row stays 'failed'.
`mousereach-watch-status` now says, under "Failed (N)", how many still have
automatic tries left and how many have none, and on each line either "failed n
time(s), tried again by itself, at most m" or "no automatic tries left, needs a
person". The JSON output carries `error_count` on each failed row.

Tests: `tests/test_failed_without_files_is_taken_in_again.py`.

## the review return's budget is time, not only a count

**What it is.** One return scan takes back, per queue (triage, re-segmentation):

  * up to `RETURNS_ALWAYS_PER_SCAN` (10) videos, whatever they take -- what every
    scan did before;
  * past that, more while less than `RETURN_SECONDS_PER_SCAN` (120 s) has passed
    since that queue's first return in this scan;
  * never more than `MAX_RETURNS_PER_SCAN` (50).

The rest are left for later scans ("deferred"), as before. Lifted quality holds
sent back to the posed folder keep their own count of ten and their own re-check
time, unchanged. All three numbers are in `watcher/review_return.py`; none is a
setting.

**Why.** Ten per scan was a count, not a time. When returns were quick (a video and
a few small files per bundle) a batch of finished reviews came back ten per pass
while the loop had time to spare, and the videos waited passes for nothing. When
they are slow, ten was already the most a scan should hold the loop for, and a
slow scan still stops there.

**What does not change.** A scan that returns ten or fewer behaves exactly as
before. A pass a person started ("Run the pipeline now") still scans again until a
scan acts on nothing; its bound on the number of scans counts ten per scan.

Tests: `tests/test_review_return_time_budget.py`; the cap of ten with the time
budget spent is pinned in `tests/test_run_chosen_takes_back_one_finished_review.py`.

## routine lines are not warnings; output sent to a file is warnings only

**What it is.** The watcher writes its log twice: to `watcher.log` in its log
folder (every line, DEBUG and up, in 10 MB parts of which the last 5 are kept)
and to its standard output (INFO and up, or as `--verbose` / `--quiet` say).

  * When standard output is not a terminal -- the watcher started hidden with its
    output appended to a file -- that output now carries WARNING and up only
    (`--quiet` keeps it at ERROR), and the first line printed says so and names
    `watcher.log`. A watcher in a console window prints as before.
  * Two routine events are logged at INFO, no longer at WARNING: the posed-folder
    scan registering a newly posed video (`force_state ... discovered ->
    dlc_complete`; `WatcherDB.force_state` has a `log_level` for such callers,
    every other bypass is still a WARNING), the scan bringing a parked or failed
    row back to intake, and "Re-segmentation queue: ... is cleared but not
    re-segmented" (named again for the same videos after every start).

**Why.** Of the watcher's warnings most were these routine lines, so the few real
faults (a locked shared database) were buried. And a file that a start script
appends the output to is held open by that script, so nothing inside the watcher
can rotate it; with every INFO line in it, it grew without end as a second copy of
`watcher.log`. Its contents now are what a person looks for there: start-up
messages, warnings, errors and a crash's traceback.

**What does not change.** `watcher.log` holds everything, as before. The existing
output file is not touched; whoever starts the watcher still decides where its
output goes. Rotating that file itself needs the start script to do it.

Tests: `tests/test_routine_lines_are_not_warnings.py`.

## a posed video's registration left half-way is finished by the next scan

**What it is.** The posed-folder scan registers a newly posed video in two writes:
the row (state 'discovered'), then the move to 'dlc_complete'. If the second failed
(a locked database) or the watcher stopped between them, the row stayed at
'discovered', and every later scan skipped it as a video it already knew: nothing
picked it up. Now the scan treats a row at 'discovered' whose posed video and pose
are in the posed folder as a registration that did not finish, and finishes it
(the row is kept; the move is made; the log says "its registration from the posed
folder did not finish (left at 'discovered'); finishing it now"). Rows in any other
state are left as before.

Tests: `tests/test_posed_registration_left_half_done_is_finished.py`.

## a main loop that keeps failing says so, and waits longer each time

**What it is.** The watcher's main loop caught every error, logged it, waited 5 s and
began the next turn, while the node's status report still said "working". A fault that
came back every turn (a broken database, a file it cannot read) therefore looked like a
healthy node, and the loop retried it every few seconds for as long as it lasted.

Now the loop counts the turns that failed in a row. Each failure is logged with the
count and the wait ("Error in main loop (3 in a row; next turn in 20 s)"), and the
wait doubles from 5 s up to at most 300 s. The node's status report carries
`loop_errors` (how many in a row, since when, the last error), and the Nodes section of
`mousereach-watch-status` shows a line "[!] main loop failed N time(s) in a row since
<time>; last: <error>". The first turn that gets through the scans and the pick without an
error ends the run (logged once at INFO) and the line goes away. A turn cut short
before the pick (a stop, a pause, the shared drive away) ran none of the code that
failed, so it leaves the count as it is. Errors inside a work item are handled by the
item's own failure path, as before, and do not count here.

Tests: `tests/test_main_loop_errors_are_reported.py`.

## the scan steps look at what changed

**What was slow.** On a processing server with large review queues the scan between two drains
could take many minutes of every cycle (the cycle timing line shows the steps): the review return,
the posed claims, and every three hours the collage retirement. Most of it was reading, over the
shared drive, files that had not changed since the last scan:

  * the review return looked at every bundle of both queues on every scan (thousands), and for
    each bundle it read the hand-score settings and the scores files' stamp again (about 50 ms a
    bundle: most of a warm pass); listing a queue also asked the share "is this a folder?" for
    every entry;
  * the posed-claims sweep opened every claim marker (one per posed video in review, thousands)
    to learn its holder, every 10 minutes;
  * the collage retirement read the whole pipeline tree inside the loop.

**What changed.**

  * **Review return, cost per bundle.** The hand-score settings and stamp are read once per return
    scan, not once per bundle (`review_return._scores_for_this_scan`). A queue is listed with the
    listing's own folder flags (`_bundles`). What the return does to a bundle is unchanged.
  * **Review return, which bundles a scan looks at** (`watcher/review_return_pace.py`,
    `ReturnPacer`). A scan looks at: every bundle that changed since it was last looked at; every
    bundle the last look asked to see again (a return refused or backing off, a claim another
    program held, a folder that could not be read, a bundle changed in the last half hour and so
    not yet compared with the hand scores, a quality re-check the time budget did not reach); and a
    share of the rest, the ones looked at longest ago, sized so that each bundle is looked at in
    full at least every `watcher.review_return_sweep_seconds` (default an hour). The scan is the
    same function with a `visit` filter applied before the per-scan cap of 10 returns, so a bundle
    it looks at is handled exactly as before, and the caches are still pruned against the whole
    listing. The whole queue is looked at on the first scan after a start, when the hand scores'
    stamp changed, when a listing fails, and on every scan when the setting is 0.
  * **What counts as a change** (all taken from listings, none by opening a bundle): the bundle
    folder's modified time; the same video's folder in the other queue; the copy of record
    (`review_records/reviews`: size and time); the ground-truth file (path, size, time); the
    video's row (state and when it was written). Each is compared for equality with what it was
    when the bundle was last looked at, never with this machine's clock, so a share clock that
    runs fast or slow cannot hide a change. A file rewritten in place inside a bundle does not
    change its folder's time (checked against a shared queue folder: of every file in both queues
    only one, a manifest the pipeline itself rewrote, was newer than its folder; review saves rename
    into place), and a copy restored with its old times looks unchanged: the sweep looks at those
    within the hour. Nothing of this is kept on disk.
  * **Whether a listing shows a folder's current time.** On an NTFS volume (local, or shared from a
    Windows server) a listing gives the time kept in the parent folder's index, and creating a
    file in a bundle need not update it until something opens the bundle. Once per process and
    queue the return makes a dot-folder probe in the queue folder, creates a file inside it and
    lists again (up to 12 s, for a client that caches listings); only if the listing shows the
    change is it trusted. Otherwise each bundle folder is opened for its own time (cheap on a
    local disk, tens of milliseconds a bundle on a network share). The probe is removed; a probe left by a
    process that died before removing it (a `.return-pace-probe-*` folder older than ten minutes
    holding only the probe's own entries) is removed by the next probe of that queue. A queue that
    cannot be written counts as "not trusted" (the slow way, never the wrong way).
  * **A scan that breaks off** (an error raised part-way, from the database or the drive) records
    every bundle it had looked at as one to look at again, so the bundle it broke off on is retried
    on the next scan, as before the pace, not left to the hourly sweep. On a share
    served from a Linux NAS the listing and every folder's own time agreed for all bundles.
  * **Posed claims.** `claim_marker.sweep_gone` takes `holders`, kept by the watcher between sweeps:
    a marker whose modified time and size in the listing are unchanged is not opened again. A
    marker's text is written before it is published and never changed in place; breaking and
    taking a claim again makes a new file. Before a claim is broken on a kept holder the marker
    is read again and only what it says then counts. The first sweep after a start reads every
    marker, as before.
  * **Collage retirement** runs on a thread of its own (`watcher/background_retire.py`), started
    when due by the scan; one pass at a time; the next is due 3 hours after the last one ended,
    as before. It writes no database row and moves only recordings, which the processing server
    never works on. A stop is seen between two collages; each collage's crop record and its two
    moves run under a lock, and an exit takes that lock, so it waits only for the collage being
    moved, never for the reading part of a pass.
  * **No step is silent.** After each scan one debug line, `Scan pace: ...`, says for each paced
    step (posed claims, version scan, shared record, parked re-pose check, collage retirement,
    review return) when it last ran and when it is next due, and what the last review return
    looked at (`N changed + M from the sweep = K of L bundle(s) looked at, J to look at again`, or
    "whole queue" and why).

**What a scan costs now.** A normal cycle's review return is the queue listings (with folder
times), the listing of the copies of record and of the claim markers (each about a second on a
warm network share), the bundles that changed, and the sweep's share of the rest (each bundle looked
at costs a few tens of milliseconds: its listing and its copy of record), plus the
unfinished-route repair every 10 minutes, which still lists every bundle the scan did not look at.
The posed claims are the two listings. The collage retirement is off the loop. What a finished
review waits for is unchanged: the next return scan after it is saved.

**Rolling out.** Code under `src/mousereach/watcher/`, `config.py` and
`video_prep/core/collage_provenance.py`: the server needs the stop-flag restart. The graphics-card
PCs run `DLCOrchestrator`, whose scan phase has no review return, retirement or posed-claim cache;
`sweep_gone` without `holders` reads every marker as before. No version in
`pipeline_versions.json` changes.

Tests: `tests/test_review_return_short_pass_matches_whole.py` (the same story played with the whole
pass and the short pass, compared file by file and row by row after every scan: a bundle answered,
deleted, added, a re-segmentation bundle released, a ground-truth file rewritten in place, a
restart under new code, the hand scores changed) and `tests/test_watcher_short_scans.py` (the
pacer's choices and its sweep, the listing probe, the setting, the claim holders, the retirement
thread, the pace line, the graphics-card PCs' scan phase).

## setup keeps every setting, and an unset pipeline root is not guessed

`save_config` (`setup/wizard.py`) merges into the file -- the settings it is given are
set, the watcher section is merged, and everything else is kept. The wizard asks for the shared
pipeline folder as its step 2 (pre-filled from the existing setting, then the machine's lab
profile) and builds the pipeline folders there, never under a guessed folder. The Setup panel's
field is the shared pipeline folder and saves `nas_root`. `config.py` does not guess: with
`nas_root` unset every shared path is `None` and `NAS_ROOT_ORIGIN` is `unset`, so each tool
says it is not configured and names `mousereach-setup`. A machine that sets `nas_root` sees
no change. Tests: `tests/test_setup_keeps_settings.py`.


## Easy and Flat videos are no longer held for the outcomes file they never get

Easy (E) and Flat (F) trays skip outcome detection, reach assignment and kinematics by design,
then reach "processed" and are filed in Analyzed with their segments and reaches (no features
file, so nothing reaches the database). That last part had stopped happening: the quality
check's structural layer still required the outcomes file and called its absence critical, so
the gate sent every Easy/Flat video to deep review. The structural layer now asks for the outcomes file
only when the per-tray step table (`watcher/router.SKIP_STEPS`) runs outcome detection for that
tray; a Pillar video without one is still critical, and a name with no recognisable tray is
held to the full set. Checked on copies of held Flat bundles: each now passes the check
and the gate. Tests: `tests/test_qc_easy_flat_no_outcomes.py`.

## a quality hold the current check would not make leaves the person's queue

When the quality check is corrected, the holds it made by mistake do not stay in deep review until a person clears each one: the return scan re-checks every deep-review bundle routed
`qc_needs_review` that holds no file a person wrote: the pose-tracking layer's stored flags are
carried over (that layer reads the whole pose file; a hold it made stays, except a ruler-variation
hold -- see "a ruler that varies within a video never holds it"), the file-based layers are recomputed. A bundle with nothing critical left goes back to the posed folder for a fresh run
(mp4 and pose files; its other files are cleared as a leftover, see "Queue leftovers" under "routing into and out of the review queues is all-or-nothing and never deletes a person's file" below)
and its row becomes `dlc_complete`, so intake takes it in its priority turn -- not `processing`,
which would block intake of new work. The first use: Easy/Flat bundles held only for the
outcomes file they never get. Bounded to 30 s of each scan; one re-check
per bundle until it changes; nothing in the posed folder is ever replaced. The posed folder usually
still holds the held video's files (intake leaves them there until archiving); the same file
there (same size and modified time, or the same SHA-256 when the times differ) is kept as the
one copy and the bundle's duplicate removed, a differing one leaves the bundle for a person (without
this most releases were refused as a clash; hashing only when the times differ keeps each release
quick). Tests:
`tests/test_release_lifted_qc_holds.py`.

## recordings left on old storage -- inventory and verified bring-in

`mousereach-legacy-inventory --from <old storage root>` (until installed on a machine:
`python -m mousereach.pipeline.legacy_storage --from <old storage root>`) lists every video
under a retired pipeline folder and says, for each, whether the pipeline root already has it:
the same file; the session's cut video, results or shared-record row; or, for a recording,
every animal session held one of those ways or by a recording under another name (blank
slots ignored). With `--bring-in` it copies each video that exists only on the old storage
into the stage folder that picks it up -- a recording into the intake, a cut video into the
shared singles folder, whatever the tray (Easy and Flat are taken last there, by the
machines' deferral, as everywhere). A recording whose cut videos all come in too goes to
`Analyzed/Multi-Animal` (it is already cut) instead of the intake. Each copy goes to
`<name>.part`, is checked against the original by size and SHA-256, then renamed; nothing
is ever replaced, and each copy is logged in `<root>/legacy_inventory/<label>_brought_in.jsonl`.
Left for a person and named in the report: names that are not pipeline names (extra text,
animal ranges), malformed animal ids, the same name at a different size, a recording
only some of whose cut videos are on the old storage, and copies of one name in several old
folders that differ in size (copies at one size are one video, brought in once). The old storage is only read. Report:
`<root>/legacy_inventory/<label>.csv` and `<label>.summary.json`; "only here" reaching zero
means the old storage holds no pipeline video the pipeline lacks. WHY: videos only in the
retired folder were invisible to every machine that could process them, and the old storage
could not be retired while they were there. Tests: `tests/test_legacy_storage.py`.
Recordings only, always into the intake. Cut videos are never brought in
(the input to MouseReach is the recording; the pipeline's own cut records which recording each single
came from): a cut whose recording comes in is reported and left, and one with no recording anywhere is
named for the rebuild route (`mousereach-rebuild-recording`). Also: a recording of the same day and tray, the
same size to the byte, under another name on the pipeline root is "renamed since it was copied" and not
brought in -- a person corrected an animal id on the pipeline's copy (for example a mistyped id), and
the old copy under the old name would have recreated the animal the correction removed.

## the backup says what failed, skips test residue, and fails loudly

The backup could report "Robocopy error ... exit code 11" for a tree on every run, and
nothing else: robocopy runs with its file listing off and its error lines
were never logged, and `mousereach-backup --once` exited 0 regardless, so the scheduled task
showed success to every check that reads task results. Run by hand, every failure was a
`pytest-cache-files-*` folder -- residue pytest leaves, unreadable, in a code checkout on a
network share; never data. Now (`watcher/backup.py`): those folders and `.pytest_cache` are
excluded; a failed run logs robocopy's own error lines (the file and the reason, first ten);
and `--once` exits 1 when any folder did not sync completely, so the task result shows it. Tests:
`tests/test_backup_reports_failures.py`.

## running watchers follow edits to the work order

The work order (`priority_order.json` at the pipeline root, or a machine's own
`watcher.work_priority`) was resolved once per watcher process, so an edit -- including a Save
in the priority panel, which says machines pick it up within a minute -- reached a running
watcher only when it was restarted. `BaseOrchestrator.work_priority` now re-resolves at most once
a minute (`PRIORITY_REREAD_S`; the file read itself was already cached for a minute) and logs the
order at the first resolve and again, marked "(changed)", whenever it changes. Applies to every
watcher once it runs this code. Tests: `tests/test_work_priority.py` (TestRunningWatcherFollowsEdits).

## every bypass of the video state rules says why

`force_state` (the escape hatch from the state machine) logs each use at WARNING with the reason
it is given -- the only record of why a video skipped its normal transitions. Seven call sites
gave none, so the log read "reason: not given" for each of them: posed-folder
discovery, orphan recovery, cross-node recovery, database-confirmed archiving, re-runs of
archived videos, crystallize and uncrystallize. Each now states its reason, and
`tests/test_state_bypasses_give_reasons.py` reads the source so a new call without one fails.

## a shared-drive outage idles re-running instead of failing videos

When the shared drive dropped, the re-run step marked each outdated video FAILED
("Archive directory not found for reprocessing"), about one a second -- infrastructure failures
recorded as the videos' fault, which a failed state must never mean. Now the processing node
offers no re-run work while the Analyzed archive cannot be seen (`_archive_reachable`): the
videos keep their state, the log says once that the archive is out of reach and once that it is
back, and the re-run step itself declines rather than failing a video if it ever gets there.
Tests: `tests/test_outage_idles_reprocessing.py`.

## the watcher's dry run only reads

`mousereach-watch --dry-run`, the step the install guide has every new machine run first,
built the whole watcher (whose start-up runs recovery) and then called the real scans, which
register files and move videos between states -- so it changed the local database and touched
the shared one. It is now a read-only
preview (`watcher/preview.py`), run before the single-instance lock, the database and the watcher
are built: the database is opened read-only, the folders the machine serves are listed, the
work order is shown, and the next pick is worked out by the watcher's own selection code on a
stand-in database that has no write methods. It can run beside a live watcher. The two old
`dry_run` methods print the same preview. Tests: `tests/test_dry_run_is_read_only.py` (the
database bytes and the folder tree are unchanged after a preview).

## a node's status report says what it is doing

Each node's report on the shared drive (`Processing/.node_status/<host>.json`) said "working"
every loop turn and nothing else, so a node churning on nothing looked exactly like a
productive one, and a node deep in a long pose looked like one whose report had gone stale.
It now also carries `doing` (the item in hand: type, video, since when -- written
as the item starts), `last_done` (the last item finished) and `done_last_hour`. The Nodes
section of `mousereach-watch-status` shows them on each node's line. A node shows them once it
runs this code. The last item and the hourly count are kept by the running watcher, so they
start again from nothing when it restarts. Tests: `tests/test_node_status_says_what_it_is_doing.py`.

## every stopped video is on a screen, with its reason and a Re-run

A video whose row is `failed` (a step went wrong and its automatic retries are used up) or
`unresolvable` (this machine has no file for it) is in no review queue. The Pipeline Dashboard
finds videos by the folders they sit in, so such a video was on no screen when its file was in no
scanned folder; its reason was only in a terminal command on the machine holding the row; a
graphics-card PC's stopped videos could be seen only from a terminal on that PC; and
`mousereach-watch-status` listed failed rows but never unresolvable ones. Now
(`watcher/stopped.py` is the one reader for every screen):

- **The dashboard's "Stopped: needs a person" tab** lists every stopped video on this computer:
  video, state, since when, and the reason (hover a row for what to do). Failed videos come first.
  A held video whose re-pose run stopped part way (its bundle parked in
  `Repose_Queue/_parked/<video>/`, no request out, its queue empty) is listed too, as "Stopped:
  re-pose unfinished": run `mousereach-repose-videos` again for it. Re-run on such a row changes nothing and
  shows that same instruction (there is no reset path for it; the re-pose command is the action). The table is read from a COPY
  of the watcher database (SQLite's own online backup into a temporary file, deleted after
  reading; about a second for a large database), never from the live file, when the dashboard
  opens and on every Refresh.
- **Re-run selected** (and the overview's "Re-run video" button for a failed or unresolvable
  video) goes through the existing reset paths only, after reading the video's row again (the
  watcher retries failed videos by itself, so the table may be out of date): a failed video
  through `WatcherDB.reset_failed`, exactly as `mousereach-watch-reprocess` (restart at the step
  its files on this computer allow, retries given back; when its files are not here the dashboard
  asks which step, the `--from-step` choices); an unresolvable video through
  `stopped.retry_unresolvable_row`, exactly as `mousereach-watch-unresolvable --retry` (which now
  calls the same function): on a processing server nothing is forced; on a graphics-card PC only
  a copy in its own DLC queue is taken back. Before, the overview's button marked a failed video
  'outdated' -- a re-run from its filed folder, which a failed video does not have. An
  unresolvable video whose filed results ARE on disk (features file and processing manifest in its
  filed folder) is still re-run from them that way, from either button, asking why.
- **The overview's "Failed" filter** matches by the folder stage OR the row's state, so a failed
  video in the working folder (shown as "Failed, needs a look") or in no scanned folder at all
  (added as its own row) is listed. A new filter, "Stopped: no file on this machine", lists the
  unresolvable ones and unfinished re-poses.
- **Other machines.** Each node's status report (`Processing/.node_status/<host>.json`) carries
  `stopped: {"failed": N, "unresolvable": M}`, counted at most every 5 minutes. The server's red
  "Needs your attention" panel shows one line for each node with failed videos ("<host>: N
  video(s) FAILED there ..."), and `mousereach-watch-status` shows both counts under each node. A
  report without the key reads "not reported", never 0. Only counts travel: a per-video failure
  record on the shared drive is an open question for the lab, not built.
- `mousereach-watch-status` lists unresolvable videos with their reasons, after the failed ones.

Tests: `tests/test_stopped_videos_are_listed_and_rerun.py`.

## filed videos that were never compared with their hand scores are compared when the scores arrive

Before the rule that holds a video until its hand scores are found, a video of a project that
requires hand scores could be filed with none, uncompared; its filed `<video>_pellet_outcomes.json`
keeps `"hand_scores": {"verdict": "never_scored", ...}`. Missing scores are the pipeline's defect
(the sheet row absent, misnamed or not matched), and when a later sheet import brought them nothing
compared them, so a pellet the pipeline and the bench disagree about stayed in the analysis data
with no flag.

Now the processing server's watcher, after every change of the hand-scores file or its manifest
(the same stamp the hold uses), looks at every filed outcomes file in Analyzed (never a superseded
copy under `Archive/`) whose kept verdict is `never_scored`, and runs the ordinary hand-score check
on it, read-only, on a thread of its own (`watcher/filed_hand_scores.py`). It writes
`<NAS root>/attention/<host>_filed_hand_scores.json`, replaced whole each time, which the Pipeline
Dashboard's red "Needs your attention" panel and `mousereach-watch-status` show:

- the scores have arrived and a pellet disagrees: one red item per video naming each pellet ("pellet
  2: the hand score says displaced; the algorithm says untouched");
- every pellet agrees: nothing listed;
- still no scores, and the cohort's sheet has been imported since the video was filed: one red item
  per cohort listing those videos -- fix the sheet, and the next import compares them (this item
  names its cohort, so a database tool can copy it beside that cohort's sheet; the per-video items
  name none, because their remedy is not the sheet);
- still no scores and no import of the cohort since: nothing yet;
- the cuts' pellet numbering is in doubt, or the check could not run, or it ran but did not compare
  the pellets (verdict label_mismatch, sheet_error or not_checked): one red item per video saying it
  was not compared and why, naming the verdict.

The filed video is never moved, re-filed, re-opened or written to (filed means done; a filed file
whose time changed could also look newer than its features file). Whether a filed video found to
disagree should be re-opened is a decision for the lab, not made: until then it is listed and left
as it is. Sessions the lab's settings exempt from the comparison (`suspended_sessions`, where that
setting exists) are passed over. What each outcomes file says is remembered for the life of the
watcher, so later runs read only files that changed. When the Analyzed folder cannot be read at
that moment, when the walk finds no outcomes file at all (an unreachable share looks empty), or
when the list cannot be written, the list is left exactly as it was -- red items are never wiped by
a failed look -- and the comparison is tried again at the watcher's next scan. Not built here: a list, per cohort, of the
sheet rows the import could not turn into a video name -- that list can only come from the import
itself (mousedb), which writes the scores file. Tests:
`tests/test_filed_never_scored_compared_later.py`.

## a list of sessions can lead within its project

The work order could say "this project, these cohorts" but not "these sessions a study needs".
The order file now takes `session_lists` beside `cohorts`: per project, files of sessions in
the shared pipeline folder (one per line, lab or pipeline ids). Within that project the listed
sessions come first, then its cohorts, then the rest. A recording counts as listed when any of
its animals' sessions is (it must be cut to reach that animal). New selector fields `session`
and `session_list`; list files are re-read at most once a minute. The priority panel has a box
for it. A panel Save now keeps keys it does not manage (notes, hand-written selectors), and keys
or list files the order cannot use are named in its status line. Tests:
`tests/test_session_list_tier.py`.

## the work order at the remaining selection points

Re-pose requests were taken from the shared queue alphabetically, so one project's older
videos could go to the graphics cards ahead of a preferred project's whatever the order said;
a GPU machine now takes them in the work order (`repose._in_lab_order`: idle-only work last, then tier, then
oldest first). And every place that sorts work by the order -- the review-return scan's order,
the review tools' queue listings and next-video choice, the re-segmentation queue -- now puts
idle-only work (Easy/Flat by default) after everything else, whatever its tier, through one
sort key, `WorkPriority.rank`. Before, they sorted by tier alone, so an Easy video in a preferred
project came ahead of Pillar videos of the next. Tests: `tests/test_repose.py`
(test_consume_takes_requests_in_the_lab_order), `tests/test_session_list_tier.py`.

## a GPU node sets aside local copies of videos already finished

Copies of videos finished long ago sat in a GPU node's own pose queue and processing folder for
good: never picked (their rows are finished) and never removed. They came from the old behaviour
where a node kept every video it cut (it keeps 2). At startup a GPU node now moves
such copies out of `DLC_Queue` and `Processing` (`DLCOrchestrator._set_aside_finished_copies`):
only when its row is finished (archived, outdated or crystallized) AND the video's processing
manifest is in Analyzed where the video belongs. Every file of that video moves together to
`<processing_root>/_finished_elsewhere/<date>/<folder>/` -- set aside, never deleted; one log line
says how many. Tests: `tests/test_set_aside_finished_copies.py`.

Later the same day the step moved to `BaseOrchestrator` and the processing node runs it at
startup too, for such copies left in its own `Processing` after the videos were filed into
Analyzed. On the server only `archived` and `crystallized` count as
finished, not `outdated`: the server re-runs an outdated video by copying its archived files down
into `Processing` while the row still says `outdated` (`_reprocess_video`), and those copies are a
re-run's working set.


## startup recovery no longer clears a review hold with an older record

At start, a graphics-card machine compares each row of its own record with the shared one
(`watcher_central.db`, `pipeline_videos`) and moves rows forward to match. A review hold
(triage, deep review) is not among the ordered states, so it ranked below every shared state
and was overwritten. Shared `archived` from a pose-only machine means "this machine handed it
off", not "analysed", so a hold could become `archived` with no results anywhere, even from a
shared record written weeks before the hold.
Now a hold is replaced only by a shared record written after it (`REVIEW_HOLD_STATES`,
`_remote_is_newer` in `watcher/coordination.py`), and never by the optional reach-table
cross-check, which cannot say when its rows were written. When either time is missing the hold
is kept. Tests: `tests/test_coordination_recovery_pathless.py`.

## the review tool restores answers by frames; doubled and misplaced answers

The gate, the return scan, the queue views and the queue index count an answer by the frames it covers, and so does the review tool's own resume (`_load_saved_review`); restoring saved answers by segment NUMBER would fail as follows. After a re-cut, an answer about other footage sat on
today's segment N: the tool counted N as done and skipped it, while the release check counted N
open, so the video could never be finished from the tool. The reviewer's fresh answer for the old
frames was saved beside the old one, and `_collect_answers` stamped the current segment's frames
onto the old answer at the next save.

Found in `review_records/reviews`:
- Files carrying two records for the same frames. Most such stretches resolve the same
  under any rule. In some, a placeholder or a left-blank `triaged` record sat first and was
  applied over a person's decision; in others, two decisions disagree.
- Touched answers that name a causal reach wholly outside the frames they record. Applied,
  they made a neighbouring segment's reach the causal reach.

What changed:
- `restore_review_for_segments` restores by frames and renumbers each answer to its current segment.
- `index_review_by_segment`, and so the results step and every "answered?" check:
  - prefers a decision over a placeholder or a blank;
  - counts two agreeing decisions once;
  - applies neither of two disagreeing decisions;
  - drops an answer whose reach is outside its own frames.
  Each of these is noted in the log.
- Answers that match no current segment are carried in the file under `unmatched_answers` and
  never applied.

Already archived videos keep their stored results until they are next run. Tests:
`tests/test_review_restore_by_frames.py`.


## the route command never flags a segment a person has answered

`mousereach-route-to-queue` does not flag whatever segments its caller lists. A caller -- for
example an integrator's scheduled bench-sheet scan -- cannot always know what a person answered: a segment with
no detected reach has no reach row in the database, so nothing there says who decided it. Such a flagged segment, which the release check counts as answered, would go straight back out with nobody looking, and the next scan would send it again. So the command reads the video's review and drops every
requested segment a person (or ground truth) has answered, matched by frames
(`answered_segments_of` in `watcher/route_cli.py`, the release check's own rule). It reports them
as "answered", and does not route the video at all when nothing is left (exit 0, tag "done").
Tests: `tests/test_route_cli_db.py`.

## a re-run finds the archived pose where it lives

Every re-run of an archived video (`_reprocess_video`) found its pose file by walking the whole
Analyzed tree: many seconds on a quiet share and minutes on a busy one, for a re-run whose own
work takes seconds. With a few re-runs queued, the node's throughput collapsed. The pose is always in the video's results folder (`Analyzed/<project>/<cohort>`)
or the same cohort folder of a per-model tree (`Analyzed/<project>/DLC Model <N>/<cohort>`), both
computable from the video id. `archived_pose_candidates` looks there first and walks the archive
only when no pose from the declared model is found there, which is the old behaviour. Tests:
`tests/test_reprocess_pose_lookup.py`.

The archive walk was only part of the cost. Most of the time went to `_reprocess_copy_set`, which decides which files to copy down. It asked
`Path.is_file()` of every entry in the cohort folder, one network stat each, before
looking at the name. It now checks the name first and uses the directory listing's own
file flag (no extra round trip on Windows). Test: `tests/test_reprocess_copy_set.py`.

## re-archiving leaves unchanged files where they are

`archive_video` swept everything already at the destination into the versioned Archive before
moving the new set in. On a re-run the video and the pose come back byte-identical: they were
copied down from the archive and never changed. Sweeping them stored another copy of the pose for
every re-run and moved the video and pose back over the share each time. Files identical to
the archived copy (`_same_file`: same size and modified time within 2 s, else the same SHA-256) are
now left in place and the local copy dropped. Only files that actually changed are a new
generation. Tests: `tests/test_archive_identical_files.py`.

## watcher commands refuse an option they do not know

The watcher's commands (`mousereach-watch`, `-watch-status`, `-watch-reprocess`, `-watch-quarantine`,
`-watch-process-animal`, `-version-check`, `-crystallize`, `-uncrystallize`, `-watch-unresolvable`)
read their arguments by hand. An option they did not know was silently ignored, so a typo such as
`mousereach-watch --dryrun` started the real watcher instead of the read-only preview. The usage text
each prints for `--help` is now also the list of options it accepts: anything else stops the command
before it does anything, with the usage, "ERROR: unknown option(s): ..." and "Nothing was changed."
(exit 2). `mousereach-watch-toggle` and `mousereach-watch-recorders` already refused unknown
arguments. Tests: `tests/test_watcher_cli_unknown_options.py`.

`mousereach-watch` itself also refuses any WORD (it takes options only): a script that ran
`mousereach-watch stop` meaning to stop the watcher instead started one (or, with one
already running, reported it and did nothing). It now exits 2 and says how stopping works
(`watcher_stop.flag` or the Stop button; `mousereach-watch-toggle --pause` to pause).

## the server sends the shared record the exports it missed

After archiving, a video's record and log go to `watcher_central.db` (the audit table `videos`).
A failed export was a warning and never retried, so archived videos from a share outage could be
missing there for good. At every start the processing node now compares its archived rows with the shared table and sends what is missing
(`ProcessingOrchestrator._export_missed_to_central`; only the server, where "archived" means filed
in Analyzed). Tests: `tests/test_missed_central_exports.py`.

A check for a video with no row at all, from any machine, would miss a video posed on a GPU PC, which already has that PC's row, so an export from the server that failed would never be sent again. The check therefore compares the
server's OWN rows (`source_machine`) with its archived videos and re-sends any that is missing or
older than the local row. It runs at start and then every 30 minutes (cycle step "scan/shared
record"), at most 50 videos per pass so a backlog never holds up the work loop. The export itself
waits up to 30 s for another machine's write to finish, instead of Python's default 5 s.


## asking a person again about a pellet they answered (--recheck)

`mousereach-route-to-queue --recheck` reopens pellets a person already answered instead of skipping
them (`route_cli.reopen_answered`): each matched (by frames) review record keeps its answer under
`answers.recheck.previous`, is marked `answers.reviewed = False` (open), and the pellet is flagged with
the question; the review file is first copied to `Analyzed/Archive/manual_corrections/`. The video
stays in triage until that pellet is answered again. WHY: an answer can be doubtful on its face --
for example "retrieved" while the frames show the pellet lying in the scoring area afterwards -- and
the person is asked again rather than the answer overridden. Ground truth is never
reopened. Tests: `tests/test_route_recheck_answered.py`.
Only a record that is an answer (`is_answered`) is reopened: a placeholder, or a pellet saved with
no outcome decided (also an older record holding the algorithm's "triaged" with no `reviewed` flag),
is already open, so there is nothing to ask again.

## each review answer records who gave it

A causal review file (`<video>_causal_review.json`, its durable copy under `review_records/reviews/`)
carried one `reviewer` / `reviewed_at` for the whole file, rewritten by every save -- so one answer
saved by a second person re-credited every earlier answer in the file to them. `save_causal_review`
now gives every answered segment record its own `reviewer` and `reviewed_at`
(`stamp_segment_reviewers`): this save's for an answer that is new or changed since the file was last
saved (compared on outcome, causal reach, phantom flag, answers, notes, true segment number --
matched by segment number, else by frame span), the earlier record's otherwise (or, for a file
written before this, that file's own file-level values). Placeholders get none. The file-level fields
are kept and mean "last save". Readers that need who answered a segment -- `update_corpus_index`,
`apply_review_overrides` (the `reviewed_by` stamped onto results), `truth_resolver`, and
`route_cli.reopen_answered` -- use the record's own values and fall back to the file-level ones
(`segment_reviewer`). Existing review files are not rewritten. Operator description:
docs/REVIEW_TOOLS.md "The record format". Tests: `tests/test_review_per_segment_reviewer.py`.

## the hand-score check runs before triage, not before filing

The comparison of a video's pellets with the session's hand scores (see "the hand-score comparison: what it compares and what holds a video" below for what it compares and where the scores come from) runs right after the analysis and the quality check, BEFORE the review gate
(`_hand_score_precheck` in `watcher/orchestrator.py`; on the processing server in `_run_pipeline`, on a
node that also analyses in `_run_local_pipeline`). WHY: at filing, a video with a triage question
went to the queue, was answered, came back, and only then met the hand score -- a disagreement sent
it to the queue a second time. Before the gate, every question about a video reaches a person in one
visit, and no video gets kinematics before it has been compared. The check is NOT inside
`review_gate.evaluate_gate`, which stays pure and is also used by
`pipeline/reprocess_to_current.py`, which compares too (it calls `hand_scores.check` before the
gate). The Run All Steps tab (`pipeline/run_all.py`) runs the watcher's own pipeline handler, so it
compares exactly here (see "the Run All Steps tab runs the watcher's own steps" below).

What each answer does now:

- **A pellet disagrees** (and no person answered it): the pellet is flagged (`flagged_for_review`,
  `flag_reason` "bench disagreement: the hand score says X; the algorithm says Y") and the run goes
  on to the gate. A flagged pellet is a triage question (`triage_status.triaged_segments`), so the
  gate sends the video to triage once, with that pellet and every other open question. Nothing is
  routed by the check itself. A reason the pipeline had already flagged the pellet for is kept after
  the bench text, "... (also: <old reason>)", so the review tool still recognises it (it looks for
  "bench disagreement" at the start) and the reviewer sees both.
- **Agrees, not required, Easy/Flat, no scores file configured**: on to the gate, as before.
- **No hand scores yet in a required project**: the video is HELD. It stays in 'processing' with all
  its files in the local Processing folder; the run stops before the gate (no triage, no
  kinematics, no filing). It is listed (grey, waiting) in `<NAS root>/attention/<host>_hand_scores.json`,
  the processing log gets one `hand_score_check` / `waiting` row, and the pipeline step does not pick
  it again until the scores file changes. When it does change, the video is run again only to be
  checked again: its segmentation, reaches, outcomes and assignment are reused, the quality check and
  the hand-score check run again. Once the cohort's sheet has been imported after the video entered
  'processing' (`processing_started_at`, kept from the first wait) and still has no scores for it,
  the session was never scored by hand and the video goes on to the gate. (Changed: such a video
  now stays held, in red, as missing its scores -- see "a video whose hand scores cannot be found
  is held as a defect" below.)
- **The check cannot run**: held the same way, listed in red (`needs_person`, kind
  `hand_score_check_failed`), and tried again when the scores file changes -- and also every 10 minutes even when nothing changed
  (`HAND_SCORE_ERROR_RETRY_S`): a check that failed on a passing fault, such as the storage drive
  dropping for a moment while the scores file was read, would otherwise keep the video held in red until the next import rewrote the scores file, up to a day later.
- **The pellet numbers are in doubt**: a review record says a segment is really another pellet
  (`true_segment_num` with `segmentation_wrong`, written by the review tool's old mislabel box) and
  the current cuts still number that stretch of frames otherwise. Segment N is then not known to be
  hand pellet N for ANY segment, so nothing is compared: the check raises `PelletNumbersUnknown` and
  the watcher sends the video to MANUAL SEGMENTATION -- the re-segmentation queue -- with the reason
  "segmentation: a reviewer said segment(s) N show a different pellet ..." and stops the run
  (`_route_pellet_numbers_unknown`; the database row becomes `deep_review`). The problem is in the
  cuts, so that is the step's review queue (holding the video in Processing would leave it where no review tool could reach it). In the queue the segmentation fixer lists it, and saving the cuts releases it
  (the reason names segmentation). The record is matched to the current cuts by its frames
  (`hand_scores.unresolved_mislabels`): once a person's re-cut puts those frames in the segment
  carrying the number they gave -- or a person saves cuts AFTER the record was written, the newest
  human statement about the cuts -- the correction is settled and the check compares again. Pellets a person answered are never compared,
  so a video whose every pellet is answered is not held. WHY: the check paired segment N with hand
  pellet N and never read `true_segment_num`, so after a mislabel it could compare a pellet with
  another pellet's hand score and flag, or pass, the wrong one.
  The review gate applies the same rule on every run (`review_gate.mislabel_on_current_cuts`, see
  "the review gate holds a segment a reviewer said is another pellet"), so a run that
  skips this check -- a kinematics-only re-run, or a video whose every pellet a person answered --
  is held there instead of being filed on those cuts.

Held videos do not count against `max_local_pending` (`_held_for_hand_scores`): they are analysed
already, and a night of them would otherwise stop all intake until the next sheet import. Videos
whose route into a review queue was refused are left out of the count for the same reason
(`_held_for_refused_route`; see "A refused route never fails the video"), and so are videos
that came in through a review return or a re-run (section "the intake limit counts only
intake"). They
occupy local disk exactly as the waiting 'processed' videos did before. The list of held videos lived
only in the watcher's memory: after a restart it was empty, every held video was picked once more,
ran in full and was checked again. (Changed: the processing server now rebuilds the list from its
attention list at start -- see "a hand-score hold survives a watcher restart" below.) On a node
that also analyses, a held video picked again keeps its row as it is (`processing_started_at` is not
re-stamped).

Removed: the check before filing (`_hand_scores_allow_filing`, and its calls in `_archive_to_nas` and
`_archive_locally_processed`), and the filing picks' skip of waiting videos. There is no second check
at filing: a 'processed' video has passed this one. Videos that were 'processed' but unfiled when
this was deployed were never compared; bringing them through the new check is a deploy step, not
something the watcher does by itself.

Visible to a person: the Pipeline Dashboard's grey line ("analysed video(s) are held before triage
and kinematics until their hand scores arrive"), the attention list, and the census, which prints
"of which waiting for hand scores: N" under the analysis line. Tests:
`tests/test_hand_score_check_before_triage.py` (renamed from `..._before_filing.py`),
`tests/test_archive_gate.py`.

## every pellet's hand score is kept with the video

Whenever the hand-score check reads the sheet for a video, `hand_scores.record` writes what the sheet
said into the video's `<video>_pellet_outcomes.json`, under a new top-level key:

    "hand_scores": {"pellets": {"1": 2, "2": 0, ...},
                    "verdict": "agrees" | "disagrees" | "never_scored" | "not_required",
                    "source_mtime": <modification time of the scores file that was read>,
                    "cohort_last_import": <the cohort's last sheet import, or null>,
                    "read_at": <when it was read, local time>}

`pellets` is keyed by segment number (the same numbering `check` compares with) and holds 0
(untouched), 1 (displaced) or 2 (retrieved) for every pellet the sheet has for that session -- also
when no pellet was compared because a person had answered them all. It is `{}` when the sheet has no
row for the session (`not_required`: a project that does not need hand scores; `never_scored`
appears only in videos filed before missing scores began to be held -- see "a video whose hand
scores cannot be found is held as a defect" below -- and is no longer written). Nothing is written for an Easy or Flat
tray, or on a machine with no scores file configured. The whole file is read, the key set, and the
file written to a temporary file and renamed into place, so every other key stays and no reader sees
half a file; `record` raises when the file cannot be read or written, so its caller can hold the
video rather than pass it unchecked. Every later writer of the outcomes file (the QC verdict stamp, `flag_segments`)
reads and rewrites the whole document, so the key travels with the bundle into the review queues and
into Analyzed. `hand_scores.score_from_outcomes(doc, pellet)` reads one pellet's kept score back, or
`(None, why not)`; it never raises. WHY: the review window's check-your-answer box can then show the
very score the pipeline compared with, from the bundle itself. Readers that do not know the key
ignore it. Tests: `tests/test_hand_score_check_before_triage.py` (the `record` tests).

## the hand-score comparison: what it compares and what holds a video

(A video with no hand scores is held as missing its scores -- see "a video whose hand scores cannot be found is
held as a defect".)

The watcher compares a video's pellets with the session's hand scores, before the review gate (`watcher/hand_scores.py`, configured by the `hand_scores` section of
`~/.mousereach/config.json` -- or, of the lab settings file on the storage drive, see "lab-wide settings come from one file on the storage drive"; README "Checked against the hand scores before triage"). A pellet that
disagrees, and that no person has answered, is flagged (`flagged_for_review`, `flag_reason` "bench
disagreement: the hand score says X; the algorithm says Y") and the video goes to triage through `route_to_queue`, as the review tool
already shows such reasons. A session with no hand scores in a required project leaves the video in
'processed', unfiled and not picked again until the scores file changes, listed (grey, waiting) in
`<NAS root>/attention/<host>_hand_scores.json`; once the cohort's sheet has been imported after the
video was ready and still has no scores for it, the session was never scored by hand and the video
is filed without the comparison (`scores_never_came`: with nothing to compare to, nothing can
disagree). A cohort with no successful import at all waits if the manifest's
`sheets_seen` lists it (its first import is coming) and otherwise files after the manifest's
`full_import_at` (the last import of every sheet) passes the time it was ready -- not the file's own
`written_at`, which a hand import of one other cohort also moves. A check that cannot run never files
the video, and its item is marked `needs_person` (kind `hand_score_check_failed`), so a wrong setting
shows in red instead of quietly stopping the filing. WHY: filing means done, so a video must not leave processing until it
has no issues; a comparison run later, on videos already filed, would move them back.
Tests: `tests/test_hand_score_check_before_triage.py`.

The same scores are also used by the review window to ask a person to look
again before saving an answer that disagrees with BOTH the algorithm and the hand score
(`review/double_disagreement.py`; docs/REVIEW_TOOLS.md "Check your answer"). It reads the score the
check kept in the video's outcomes file (`hand_scores.score_from_outcomes`, see "every pellet's hand
score is kept with the video" above), not the scores file: a reviewer needs no setting, and a video
analysed before scores were kept simply gets no box.

The Pipeline Dashboard shows every item of every list in `<NAS root>/attention/` whose
`needs_person` is true in a red "Needs your attention (N)" panel (hidden when there is none), and
counts the waiting ones on a grey line (`watcher/attention.py`, `dashboard/widget.py`
`_update_attention`). The panel is in the closed section "Needs your attention: problems and
videos waiting for a person": the panel is filled when a person opens that section, then every 5
minutes (while it is open) and on Refresh. The closed section's title carries the number of red
items ("Needs your attention (3)", red; no number at 0), counted from the attention lists and the
nodes' status files by the folder scan's worker thread, once per scan
(`dashboard/attention_count.py`). Tests: `tests/test_attention_panel.py`,
`tests/test_dashboard_opens_light.py`.

## the shared version index is no longer in WAL mode

`pipeline_records/version_index.db` (on the shared drive; written when a manifest is written, read by
the dashboard on any machine) opened itself in SQLite's WAL mode. SQLite documents WAL as unsafe on a
network filesystem: its `-shm` index is shared memory, which machines reading the file over the share
do not share. It now uses the default rollback journal (`PRAGMA journal_mode=DELETE`), which also
converts a file left in WAL by older code. Writes stay best-effort and the index stays rebuildable from
the manifests. Tests: `tests/test_version_index_journal.py`.

## a re-pose request is never claimed twice

A graphics-card machine claims a re-pose request by moving it into `Repose_Queue/.inflight/`. The move
was `os.replace`, which overwrites: a request published again while another machine's claim for the
same video was still in flight was claimed a second time, and two GPUs posed one video. `_claim` in
`watcher/repose.py` now refuses an existing claim (os.rename on Windows; a hard link elsewhere), the
second machine logs "another node already holds this re-pose" once and leaves both files alone, and
the leftover request is closed by the existing "already satisfied" check when the pose lands. Tests: `tests/test_repose.py`.

## recording days and hours

A recording PC paused whenever its recording program was open, and a program left open after the
day's recording kept the PC idle until someone closed it. A lab usually knows when recording can
happen at all, so that is now configuration: `watcher.recording_days` (e.g. "Mon-Fri", or a list) and
`watcher.recording_hours` (e.g. "08:00-18:00", may cross midnight). Outside them the guard does not
even read the process list and an open program does not pause the watcher; inside them nothing
changed. Both empty by default (any day, any hour = the old behaviour); an unreadable value is treated
as empty, which pauses more, never less. (With watcher.pause_during_recording_hours true, unreadable or empty days AND hours mean there is no window, and the watcher then never pauses for recording.) Set from Watcher Control ("Recording happens only on" /
"...between") or `mousereach-watch-recorders --days ... --hours ...`; a running watcher follows edits.
The schedule is used instead of a "pause only while a recording is being written" mode: the schedule is a surer signal than the files. Tests:
`tests/test_recording_hours.py`, `tests/test_watch_recorders_cli.py`,
`tests/test_control_widget_recording.py`.

## a finished video carries no error message

A row's `error_message` is its current error, but reaching 'archived' did not clear the previous one:
archived rows could still show failures from runs that later succeeded (for example "Archive
directory not found for reprocessing" from a share outage), and every status view read them as current. `update_state` and `force_state` clear it on the way to
'archived', and each watcher start clears it on rows already archived (`clear_errors_on_archived`;
logged once with the count). Other states keep theirs ('unresolvable' uses it for its reason). The
history stays in `processing_log`. Tests: `tests/test_archived_clears_error.py`.


## a posed video is claimed with an exclusive create

Before taking a video in from `Processing/Posed`, a processing machine claims it with a marker in
`Processing/Posed/.claims/`. The marker was written, read back after half a second and trusted --
two machines could both believe they had won -- and every marker was deleted after 24 hours whatever
its holder was doing, so a video one machine had held for a day (in review, say) could be taken in
by another. The claim is now the exclusive create the review queues already use
(`watcher/claim_marker.py`): exactly one racing machine's create succeeds. The holder keeps it while
the video's files are in the posed folder (through analysis, review and failure -- intake copies the
files and leaves them, and only archiving removes them), and lets go after archiving has removed
them; if a file cannot be removed the claim stays. A sweep every 10 minutes (`_sweep_posed_claims`,
shown as "posed claims" in the cycle timing line, formerly "stale claims") breaks another machine's
claims once that machine has stopped writing its status report for 3 hours (file-server clock);
claims every video in the posed folder that this machine has in hand and that has no claim -- under
the 24-hour rule most posed copies of videos in review had lost theirs, so to any machine taking in posed videos they looked like waiting work; and lets go of this
machine's claims on videos that have left the folder or are waiting again. A machine that
finds a video held elsewhere records that it did no work (counting the refusal as progress would pick the same video again at once) and leaves the video out of its choices for 10 minutes, so
the next one in the work order is taken in. A claim folder that cannot be made means no intake, not
intake without a claim. Tests:
`tests/test_posed_intake_claims.py`.

A video in a review queue (triage or deep review) is claimed by no machine: the sweep lets go of
this machine's claim on it, and intake does not take it in while its bundle is in a queue. The
machine that takes the finished review back takes the posed claim at that moment, whoever's marker
is there, so any pipeline machine can do the next run. The record the routing machine keeps (state
`triage` or `deep_review`) is picked by no work list. Tests: `tests/test_pose_first_loop.py`.

## setup finds the lab's own profiles, and a profile fills in the whole role

`mousereach-setup` and the Setup panel pre-fill a machine's settings from the lab's machine
profiles. Four defects, all in `setup/wizard.py` and `setup/setup_widget.py`:
1. The lab's file sat beside the code, git-ignored, so no machine that pulls the code had one, and
   setup fell back to the shipped `.example` -- whose drive patterns matched real machines and
   offered them a retired folder layout. Now the file is looked for at `MOUSEREACH_LAB_PROFILES`
   (one shared copy), then `~/.mousereach/lab_profiles.json`, then beside the code; the template
   is never matched (it now holds placeholders only).
2. A profile's `hostname` rule was documented but never checked, so two PCs with the same drive
   layout took the same (first) profile. It is checked now; every rule given must hold.
3. Only five watcher settings were taken from a profile; `mode`, `also_process`,
   `pause_while_running` and the recording days and hours were dropped, so a recording PC set up
   from scratch would not pause for the recording program. Every profile setting is now filled
   in where the machine has none, and other sections (e.g. `backup`) are added when missing.
4. The Setup panel's Detect overwrote both folders with the profile's, and Save let the profile's
   watcher settings replace the machine's. It now fills only what is missing, like the wizard.
A machine's own settings are never replaced by a profile. Install Step 6/7 rewritten. Tests:
`tests/test_setup_lab_profiles.py`. Also: `mousereach-setup --list-roles` names the file it read and
marks the role this machine gets ("<- THIS MACHINE (hostname match)"), and an identity file
(`~/.mousereach/machine_role.json`) naming a role that is not in the profiles is reported instead of
silently skipped.

## the census lists collages by name

The pipeline census (`mousereach.census`, which an integrator may run on a schedule with a time limit)
found collages with `rglob("*")` and an `is_file()` check on every entry: one round trip to the share
per file. On an archive root of many files, few of them collage-shaped, that could run past the
caller's time limit, leaving the caller with the previous run's counts. `collect_collages` now walks with `os.walk` and
filters on the name, the walk's own listing saying which entries are files -- the rule
`walk_analyzed` already followed -- with `walk_onerror` keeping rglob's rule for a folder that
cannot be listed. Tests: `tests/test_census_collage_listing.py`.

## a ruler that varies within a video never holds it

The quality check measures the ruler (the SABL-SABR distance) across the video. A variation over 15%
was a 'critical' flag, which sent the whole video to deep review for a person. It is now a warning:
recorded in `_triage.json`, never a reason to hold. Why: the millimetre scale is an
estimate (one median per pellet segment, over the segment's steady middle), every kinematic also
exists in pixels, and no conclusion is drawn from a single reach -- data preparation and statistics
average such variation away. Videos already held for it are released by the review-return scan
(their stored flag is recognised by its text, `triage.RULER_UNSTABLE_DESC`). A pose file with no
ruler points at all is still critical: that is a wrong model, not variation. Tests:
`tests/test_release_lifted_qc_holds.py`.

## Easy and Flat are session-only -- not segmented, never held, reaches and attention

Design: Easy and Flat trays are never held for a person; their pellet outcomes do not
matter (pellets are presented, but which pellet a reach went to is not used); they are not segmented;
they need no kinematics; their attention is wanted; they come last, behind every other priority. One
test decides it everywhere: `config.is_outcome_free_tray` (tray letter E or F).
* **Not segmented.** The segmentation step writes one whole-video span (a single boundary at frame 0,
  `segmenter_algorithm` "whole_video_outcome_free_tray") instead of running the segmenter, so reach
  detection runs over the whole session and the ruler is one estimate for the video. Checked before
  the keep-human-boundaries rule. Verified on a filed Easy video: the same reaches either way, and a
  whole-video ruler close to the per-segment median.
* **Never held.** The gate passes them (`review_gate.evaluate_gate`); the quality check no longer counts
  their segments. Videos already held by the machine (a quality flag or failed segmentation) are
  released by the review-return scan even when a person's file is in the bundle -- what a person can
  answer there is an outcome -- and that file is kept where it is, in the bundle folder, with a
  note, listed under 'Folders left for a person' in the Review Queues tab (earlier versions kept
  it with the set-aside outputs). A session a person
  flagged by hand stays.
* **Reaches and attention, no kinematics or outcomes.** After the gate, `FeatureExtractor.
  extract_session_only` writes the features file: each reach's id and frames and the span's
  `attention_score`, every kinematic and outcome field empty. The database takes reaches only from a
  features file, and the session's reach count and mean attention are worked out from those rows.
* **Filed ones.** The version scanner still never re-runs Easy/Flat for version changes (they would get
  nothing they use, and a re-pose would spend GPU time), with one exception: a filed one with no
  features file -- every one filed before this day -- is marked outdated from segmentation once, pose
  kept. The work order's idle-only rule (`idle_only_tray_types` E, F) runs it only when nothing else waits.
Tests: `tests/test_easy_flat_session_only.py`, `tests/test_release_lifted_qc_holds.py`.

## a lost recording is rebuilt from its singles; singles are never fed

The input to MouseReach is the multi-animal recording: the pipeline's own cut is what records which
recording and grid position each single came from. Feeding singles into the singles intake (as the ASPA
feed did, or by hand) skipped that. Now:
* `mousereach-rebuild-recording` (video_prep/core/rebuild.py) rebuilds a recording that exists nowhere
  from its singles: each one back in its 480x540 cell of the 1920x1080 grid (the cut's own layout,
  `cropper.CROP_COORDS`), black for an empty position, refusing singles that do not line up in time or
  are not 480x540, never replacing anything. The file says it is rebuilt, and a record goes to
  `<nas_root>/pipeline_records/rebuilt_recordings/`. It is written into the recording intake.
* `mousereach-aspa-feed` rebuilds ASPA recordings that are lost instead of copying cuts: a cut whose
  recording survives in the archive is left to the recording import; otherwise the cuts of one day and
  tray that are the same length to the frame are rebuilt as one recording (every cut of a recording is
  exactly as long as it). Positions come from a recorded group holding all of them (nearest day), else
  id order; the record says which. A position no cut fills is empty. More than eight cuts of one length,
  or an unreadable cut, is named for a person. (Copying the nearest recorded day's groups instead is
  not safe: groups change from day to day, so it would pair cuts of different recordings.)
  Also for a person, never rebuilt: cuts as long as a recording that survives that day (they came out
  of it under a name it does not list -- an identity question), cuts as long as another cut of that
  day whose recording survives (same reason; this catches a recording trimmed after it was cut), and
  cuts under a minute long.
* `mousereach-aspa-import-collages` reads two kinds of name that are not in standard form: a
  separator typo between ids (read as a comma when that gives exactly eight ids and one reading), and
  one recording holding two cohorts on different runs (`_AP3,BP1`), copied in once per run with the
  other cohort's seats empty. Each is listed by the dry run and kept in the mapping file with its
  original name. Before this, such a recording was left out and its animals' cuts looked lost.
* `mousereach-aspa-name-audit` (aspa/name_audit.py) checks every archive recording's name against
  ASPA's own cuts (each cut traced to its recording by length, or through the recording naming it or a
  cut exactly as long when the recording was trimmed after it was cut; every disagreement confirmed by
  the picture -- the cut matches one seat of the recording far more closely than any other --
  because two recordings of one day can be a few frames apart in length by chance) and writes
  `<nas_root>/pipeline_records/archive_name_conflicts.json`: recordings whose seats the cuts name for
  animals they do not list. The import runs the same check on the days it imports and does not copy a
  contested recording in. A recording held in quarantine counts as in the pipeline for the import and
  the feed. Nothing is renamed: which name is right is for a person.
Tests: `tests/test_rebuild_recording.py`, `tests/test_aspa_feed_to_shared_folder.py`,
`tests/test_aspa_name_audit.py`.

## triage shows why, and never takes an answer the pipeline would drop

Videos a reviewer had answered could come back: an answer was dropped by the review matching without a
word on screen -- because it named a reach outside the segment's frames, or answered a segment only a
few frames long -- and the video then asked again, sometimes about a segment already answered more than
once. Now:
* the review tool refuses those two kinds of answer at the moment of answering and says why and what
  to do -- if the event belongs to another pellet, save nothing and Escalate
  (`causal_review_io.answer_problem`, the same tests `index_review_by_segment` applies);
* a banner in triage lists every open question and every earlier answer that was not used, with the
  reason in plain words (`plain_review_note`);
* a triaged segment too short to be a pellet presentation sends the video to deep review with a
  segmentation reason (gate) and moves a bundle already in triage there (return scan), because no
  answer in triage can count for it; a person's deep-review clear that kept the cuts means there is no
  pellet there to ask about.
* the banner also gives the routing reason, and beside each pellet the reason it was sent back when
  another system marked it: `mousereach-route-to-queue` takes per-pellet words in a worklist
  (`segment_details`) and stores each as that pellet's `flag_reason` -- so an integrator's bench check
  can say, per pellet, what the hand score and the algorithm each say. Finished videos sent back for
  a new pellet had looked like the reviewer's earlier answers being lost.
Tests: `tests/test_triage_answers_that_cannot_count.py`.

## a video leaves the re-segmentation queue only once it is re-segmented

The deep-review queue (`Processing/Review/deep_review`) is where a video's cuts are fixed.
A clear marker (`{video}_deep_review_cleared.json`) does not release a video on its own, whatever is in it and whenever it was written, because that would let an escalated video bounce: the
triage tool's "Escalate: bad segmentation" button moved it here, a clear left over from an
earlier deep review went with it, and the return scan released it within seconds; it re-ran
on the same cuts and was back in triage before anyone could fix them.

What holds now:

1. **Escalating sets aside an earlier clear.** The button
   (`review_gate.escalate_to_deep_review`) renames any clear in the bundle to
   `{video}_deep_review_cleared_superseded_<time>.json` before moving it. The file is kept
   and travels with the bundle; nothing reads it as a clear. Only the button does this --
   the watcher's own routes into the queue fire only when there is no clear.
2. **A clear releases a video only if a person has re-segmented it since it arrived**
   (`review/resegmented.py`): the segments file was saved by a person in the segmentation
   fixer (`boundary_source: "human"`, `corrected_at`) after the bundle's `routed_at`.
   Hand-set cuts from before it arrived do not count. With no readable `routed_at` the
   arrival is the latest of the routing record's modified time, the review manifest's
   `provenance.staged_at` and the bundle folder's creation time
   (`resegmented.entered_deep_review_at`). A bundle that cannot be dated cannot leave. A ground-truth file does not count
   either: nothing writes its boundaries into the segments file, so a
   video released on it was cut again by the segmenter exactly as before. And "cleared"
   means the clear marker and nothing else -- the return scan
   (`review_return._deep_review_cleared`) makes the same test as the review gate; a ground-truth file in the bundle does not count as a clear by its presence alone.
   In the triage queue's scan, a bundle whose segmentation reported failure is diverted to
   re-segmentation unless it has a clear marker or ground truth certifying the WHOLE video
   (the gate passes such a video clean, `review_gate.evaluate_gate`); partial ground truth
   no longer stops the divert (the gate would send that video to re-segmentation anyway). The return scan enforces it (one log line per video per
   watcher run); the review tool's Clear button and its complete-answers auto-clear refuse
   and say why; `mousereach-review-release` and the Review Queues tab list such videos as
   "not re-segmented since they arrived". Easy and Flat trays are never segmented and are
   exempt.

After the person's save, the video re-enters the pipeline with the person's cuts as its only
cuts; everything computed from cuts is recomputed from them, and if questions remain it goes
to triage again -- now about the new segments.

Tests: `tests/test_escalation_voids_old_deep_review_clear.py`.

Names: the tools and operator docs call this queue the
**re-segmentation queue** (and its review tool Re-segmentation Review);
"deep review" is kept for ground-truthing with the ground-truth tool. The
sections above keep the old name as they were written. Folder, database state
and file names are unchanged.

## lab-wide settings come from one file on the storage drive

Before this, every setting was read only from the person's own `~/.mousereach/config.json`. A
setting the whole lab shares therefore had to be typed into every person's file on every PC, and
anyone whose file lacked it silently got nothing: a reviewer with no `hand_scores` section never saw
the review window's "check your answer" box.

Now `config.lab_setting(key)` looks a setting up in this order: the person's own `config.json` if it
has the key (the whole value, sections are not merged), else the lab settings file
`<nas_root>/mousereach_lab_config.json`, else unset. The file is found from `nas_root` alone, which
every machine and user already has: no environment variable, no per-user or per-PC step. Both files
are read on every call, so an edit reaches a running watcher and an open review window. A missing or
unreadable lab file (not JSON, or not a JSON object) is reported once per run as a log warning naming
the file, and the setting stays unset -- the same as before the file existed. A user config with no
`nas_root` has no lab file and says nothing. (Not for the hand-score settings and the filing rules:
those two stop instead of reading "unset" -- see "an unreadable lab settings file holds the
hand-score check" below.)

WHY a new file rather than the lab profiles file (`setup/lab_profiles.json`): that file holds per-PC
DEFAULTS that `mousereach-setup` copies into a PC's `config.json` once, matched by hostname and found
through `MOUSEREACH_LAB_PROFILES`. The lab settings file is the opposite: read live, the same for
everyone, never copied. Keeping them apart keeps it clear whether an edit takes effect by itself
(lab settings) or only after setup is re-run (profiles).

Reader of it today: `hand_scores.settings()`, which every hand-score reader goes through -- the check
before triage (`check`), the scores-file stamp the watcher uses to avoid re-checking a waiting video
(`scores_file_stamp`) and the attention list (`_write_score_attention`). The review window reads no
setting: it reads the score the check kept in the video's outcomes file (`score_from_outcomes`). The "check could not run" attention message now names the lab file as the usual place to fix
the setting. Operator steps: INSTALL.md, Part 6, Step 4. Tests: `tests/test_lab_config.py`.

## startup recovery no longer adopts another machine's claimed single

A single that a machine has claimed for pose sits in `Single_Animal/.inflight/<that machine>/`
on the shared drive, and the shared record's file path for the video points at that claimed
copy. Because the folder is shared, that file exists for every machine. When a graphics-card
watcher started, cross-node recovery asked only "does the recorded file exist?", got yes, and
took the other machine's in-progress ('dlc_running') video as its own. The startup reclaim then
put it back in this machine's queue, and the video was posed a second time. Every restart of a
graphics-card watcher did this to all the videos the CPU pose pool was posing at that moment.

Recovery now treats a file in ANOTHER machine's claim folder as "not on this node"
(`coordination._file_on_this_node`). The video is recorded as being elsewhere (unresolvable on
this node, with the holder named), exactly like any video whose files are on another machine,
and is never picked up here. A file in this machine's OWN claim folder is still its own.

What an operator sees: nothing, except that a graphics-card watcher no longer spends its first
minutes after a restart on videos another machine already has. A machine that adopted such
videos before this change records them as elsewhere at its next restart.


## Filing folders come from the lab settings

**What was wrong.** Which folder under `Analyzed` a project's finished videos go
in was written into the code: a fixed map of project codes to folder names,
and per-cohort folders for two codes only. A second project of the same grant
was therefore filed BESIDE the grant's folder, not inside it, all its cohorts
in one folder, and changing that needed a code change. Several lookups also
assumed a filed video sits exactly two folders below `Analyzed`
(`<project>/<cohort>`): the version scan's index, its per-video manifest
lookup, and the route tool's outcomes lookup.

**What it is now.**

- `config.filing_rules()` reads the `filing` section of the shared lab settings
  file (`<nas_root>/mousereach_lab_config.json`) -- the lab file ONLY, never a
  person's own config.json, so every machine files in the same place. It is
  read at most once a minute. A malformed rule raises, and the archive step
  stops with that message rather than filing somewhere unexpected.
- `AnimalID.get_project_and_cohort` applies the rule; a project with no rule
  files under `<CODE>/<CODE>`.
- `archive.core.filed_folder(video_id, root)` is the one answer to "where is
  this video filed"; `get_archive_destination` is it under `Analyzed`.
- The version scan's index walks every folder (the pruned walk of
  `pipeline/analyzed_tree.py`), at any depth. The per-video manifest lookup
  and the route tool look in the filed folder first and walk the tree only if
  the file is not there.
- Review bundles that carry no copy of their video record absolute paths into
  `Analyzed`. When the manifest's path no longer exists and the bundle has no
  copy, `review/bundle_media.py` now looks where the video is filed now, and the
  per-model pose tree beside it (`<project folder>/DLC Model <N>/<cohort folder>`).
  The queue index and the review window look there too for saved reviews.
- The work-priority labels of a video include every level of its project
  folder, so the work order may name a grant or a project.

**Moving videos when a rule changes.** Changing a rule moves nothing. Until the
filed videos are moved, the reconcile report lists them as in the wrong place,
and the watcher re-runs nothing because of it. To move them: stop the
processing watcher with its stop flag; move each old cohort folder to its new
place on the same drive (a rename; nothing is copied); move each per-model pose
tree's cohort folders the same way (`<project folder>/DLC Model <N>/<cohort
folder>`); restart the watcher. mousedb's reach import recognises a results
file that only moved (same name, size and time as a ledger entry whose old path
is gone) and carries its ledger entry over instead of importing it again.

**Not changed.** `review/staging.py resolve_canonical_paths` still looks for a
video in `<root>/CNTnn/`, which matches no layout the filing rules produce; the review lookups
that depend on it ("beside the canonical video") find nothing there today,exactly as before. Making that lookup work
would change which copy of a review wins and add a lookup per video to every
version scan, so it is left for its own change.

Tests: `tests/test_filing_rules.py`.

## the version scan walked the archive once per manifest-less video

**What was wrong.** The scan builds one index of every processing manifest in
`Analyzed` (`ReprocessingScanner._index_archive`). For a video the index did not
hold, it fell back to
`iter_files(archive_dir, "<stem>_processing_manifest.json")` -- a full recursive
walk of the whole tree, to look for ONE file name. A video with no manifest on
disk never satisfies that fallback, so it paid a whole-tree walk on every pass,
for ever, and the cost grew with the tree.

**What it cost.** Measured read-only against a copy of a watcher's own database
and cache, nearly the whole scan was the per-video loop, not the one index walk,
and nearly all of that loop was the fallback walks: one full walk for each video
with no manifest. Pass times grew far faster than the archive did, so this was
not corpus growth. **The orchestrator processes nothing while a scan runs**, so
a video taken in could wait hours to start.

**What it is now.** `_deep_manifest_index()` does that walk at most ONCE per
scan, on first need, and every missed stem is served from it; it is dropped at
the start of each scan because the tree changes between passes. Same tree, same
exclusions (never inside a superseded folder), same first-hit-wins order, so the
manifest found for any given stem is unchanged -- scanning the same archive
gives the same scanned, current, outdated, no-manifest and error counts either
way.

**Still per-video, deliberately.** `_segments_human_fixed` and
`_divert_mislabel_to_deep_review` each walk the tree, but are reached only for a
video whose pending review declares a segment mislabel -- a rare case. Left alone rather than widening the change on an unmeasured cost.

Tests: `tests/test_version_scan_walks_once.py` asserts the WALK COUNT does not
grow with the number of videos the index missed, and that the fallback still
finds a manifest filed outside the indexed folders while still never reading a
superseded one.

## ignore windows reach the kinematics; a review handed as a file is read; failed videos are retried

Three open items, closed together.

**Ignore windows now change the measurements.** The review tool's "Ignore
windows" box marks frame ranges where something other than a reach moved the
pellet. The answer was saved as `answers.abnormal_ranges`, carried onto the
segment as `abnormal_ranges`, and read by nothing outside `review/`. Now
`FeatureExtractor.extract` (kinematics/core/feature_extractor.py,
`split_reaches_by_ignore_windows`) leaves out every reach that overlaps a
window by any frame before the temporal context,
the pellet positioning and the per-reach features are computed. The segment
record gains `n_reaches_left_out`, `reaches_left_out` (each left-out reach's id,
frames and the window) and `ignore_windows`; `n_reaches` is the number
measured. Extractor version 2.1.0 -> 2.2.0. The output is the same for a video
with no ignore windows, so `pipeline_versions.json` declares 2.1.0 compatible
(the segmenter 2.2.3 precedent) and the archived videos whose review carries
a window are marked for a kinematics-only re-run by hand, once, instead of
staling the whole archive. They are found as every file in
`review_records/reviews/` with a non-empty `abnormal_ranges`.

**A review handed to the truth layering as a FILE is read.** The extractor
passes its `review_path` -- the review file -- to `resolve_truth_layers` as
`primary_dir`, and `truth_resolver._review_doc` tried only `<dir>/<stem>/<file>`
and `<dir>/<file>`. A review saved only in the processing folder was never
read by the layering; the durable copy of record normally covered it. The
lookup now accepts the file itself, and only when it is this video's review by
name.

**A failed video is retried later.** A crash in segmentation, reach or outcome
detection marks the video 'failed'. `ProcessingOrchestrator._select_work_item` has a drain bucket between archive and intake (placed ahead of intake so that a due retry runs when its hour is up
rather than whenever intake and pipeline both happen to come back empty): a 'failed' row is put back to
'processing' and run when `_failed_retry_due` holds -- `error_count` below
`watcher.max_retries` (3), at least `RETRY_FAILED_AFTER_S` (one hour) since
`last_error_at` after the first failure and a growing wait after later ones (see "a failed
video with no files here is taken in again"), and the video and a runnable pose still in this node's
Processing folder. The attempt is written to the processing log as step
'retry'. A video that has used up its retries stays failed and is listed by
`mousereach-watch-status`; `mousereach-watch-reprocess` still resets it. The
case this is for: a transient failure such as "[WinError 5] Access is denied"
on a `_segments.json.tmp`. The GPU role is unchanged: it already re-drives a failed pose at startup.

Tests: `tests/test_ignore_windows_leave_reaches_out.py`,
`tests/test_truth_resolver_reads_review_file.py`,
`tests/test_failed_videos_are_retried_later.py`.

## a GPU node's shared-record writes survive an unreachable shared database

A GPU node restarted while `watcher_central.db` is locked must not lose shared-record writes. Four guards in `DLCOrchestrator`'s shared-record code:

1. **Writes were dropped while the coordinator was unavailable.**
   `_sync_to_connectome` returned before queuing when `self.coordinator` was
   None, so every state change between a failed startup connect and the
   reconnect was lost for good (a hand-off to Posed, a pose start). Now the write is queued in the same failed-writes list that a
   locked database already fed, and the reconnect lands it.
2. **A write that failed just before a stop was lost with the process.** The
   failed-writes list is memory only. It still is -- the durable copy is the
   node's own `watcher.db` -- because the startup fill now brings the record to
   it (3).
3. **The startup fill only ADDED rows that were missing entirely.** A row of
   this host that existed but was behind stayed wrong. `_put_missing_on_shared_record`
   now also corrects every row carrying this host's name whose state differs
   from the local one, with `sync_video_state_unless_newer`, so a row updated
   since (by this host's later write or another host's) is left alone. Rows
   owned by another host are never touched. It also marks itself pending when
   it could not run at all (coordinator None), so the reconnect's next scan runs
   it instead of forgetting it.
4. **The reconnect was tried only when a collage came up for selection**, so a
   node that started mid-pose stayed disconnected until that pose ended. The
   scan phase now tries `_retry_coordinator` first, and a successful reconnect
   schedules the reconciliation for that scan.

The processing server's `ProcessingOrchestrator` does not use this path (it has
no coordinator and writes `videos`/`processing_log` through `export_to_central_db`,
whose own re-send is `_export_missed_to_central`).

Tests: `tests/test_shared_record_survives_a_lost_connection.py`.

## failures are not silent in review and the watcher

**Clearing a deep review stops if the answers did not save.** Carrying on would send the video onward and lose what the person had entered. The person sees
"Your answers did not save" and the video stays where it is.

**A database column that cannot be added is now reported.** Only "already exists",
the normal case, stays quiet.

**These now write a line to the log instead of saying nothing.** What the code does
next has not changed, so look in the log when a video behaves as if something were
missing:

- An unreadable review, status, routing or segments file, which still counts as
  absent. A file that does not exist is normal and stays quiet.
- An unreadable human review file in the truth layers, logged as an ERROR, because
  the video is then measured without those answers.
- A release that could not be undone, logged as an ERROR, because that bundle is
  left split between two folders and needs a person to put it back together.
- A triage verdict that could not be written into a results file, a leftover file
  after archiving, and a failed check of the archive or of this node's own videos.
- A saved reach answer that could not be restored to the screen, and a video left
  out of the re-segmentation queue because it could not be read.
- Old ground-truth corrections that could not be applied.

The log is not somewhere a reviewer looks, so only the first change above reaches
the person at the moment it happens.

**The rest were read and left alone.** Of 149 silent handlers in these two folders,
the others only affect the display, an optional feature, or something retried on the
next pass.

## both ends of a reach are anchored at the nose

**What changed.** A reach starts and ends at the nose, and the hand is hidden there
just before it is detected and just after it disappears. Every measure of where the
paw is now counts two extra frames: the frame before detection, with the hand between
the left slit corner and the nose, and the frame after the paw disappears, with the
hand between the right slit corner and the nose. Before, the wrist velocity and
trajectory columns ignored these frames, and the per-point columns placed them using
the wrong frames.

**What to expect in the numbers.** Paths get longer. Peak speed leaves out the steps to and from an anchor (see "peak speed and speed at the apex leave out the anchor steps" below). Duration does not change, because it still counts detected
frames. The extractor is version 2.3.0 and no older version counts as current, so
every filed video has its kinematics recalculated, with old results kept in the archive.

**When a landmark cannot be trusted.** Each reach row says how each anchor was placed,
and a reach with no anchor has empty path measures. It is not measured from a guess.

**Where the detail is.** `kinematics/core/anchored_path.py` explains the rule, and
`docs/KINEMATICS_FIELDS.md` section 6.1 lists every place that reads paw position and
why it does or does not use the anchors.

## peak speed and speed at the apex leave out the anchor steps

**What changed.** Peak speed and speed at the apex, for the wrist and for each paw
point, now come only from steps between two detected frames. The first and last steps
of a path join a calculated point to a detected one and are charged to a single frame,
so they say how far apart those places are, not how fast the hand moved, and they dominated the peak on many reaches. The path, its length,
its straightness, mean speed and velocity correlation still run nose to nose.

**What to expect in the numbers.** The wrist's peak speed and speed at the apex return to
what they were before extractor 2.3.0 on the same reach. A reach whose furthest point is its last
detected frame has no speed at the apex, because no detected frame follows. A reach of
one detected frame has no peak speed. A reach with no anchor now does have both, since
neither reads an anchor. No column was added or removed.

**What happens to filed videos.** The extractor is version 2.4.0 and no older version
counts as current, so the watcher's version scan marks every filed Pillar video for a
kinematics recalculation (old results go to the archive) and works through them on its
own. Until it finishes, a file can hold rows from both versions: `extractor_version` on
the row says which.

**The midpoint is settled.** "Between the slit edge and the nose" is the midpoint, held
in `ANCHOR_FRACTION_FROM_NOSE`.

**Where the detail is.** `tracked_steps` in `kinematics/core/anchored_path.py` and
sections 5.4, 6.1 and 6.2 of `docs/KINEMATICS_FIELDS.md`.

## values in seconds use the video's own frame rate; speeds read through repeated frames

**What changed.** The kinematics divided every frame count by a constant 30 to get
seconds. That number was an assumption written into the code, not a measurement. Videos
recorded at 60 frames per second (their header says so, and their recordings run in real
time at that rate) therefore carried segment lengths, time to first reach, time to outcome
and inter-reach intervals twice as long as they were, and `velocity_at_apex_mm_per_sec`
converted on the wrong time base. Since extractor 2.5.0 the rate is read from each video:
its header first, then DeepLabCut's record of that header (`<pose>_meta.pickle`), or a
rate a lab states in its own configuration (`FeatureExtractor(frame_rate=...)`). The
features file records the rate and where it came from (`frame_rate`,
`frame_rate_source`). With no rate (no video beside the pose and no pose record), a line
says so and the kinematics are not written, so the video is held in Processing like any
other kinematics problem instead of being filed with its seconds missing.

**Same fix elsewhere.** `mousereach-real-kinematics` (speeds per second, accelerations,
jerk and durations) and the explorer's `duration_sec` read each video's rate the same
way; `dlc_to_trc` no longer defaults to 200 frames per second.

**Speeds read through repeated frames.** A video's frame rate is how often it shows a
frame, not how often the camera took a picture. A recording program that writes frames
faster than its cameras deliver pictures repeats the last one, so step by step the hand
moves nothing, then two frames' worth: peak speeds read about double, a speed at the
apex nothing or double by which frame the apex fell on, and the smoothness and
velocity-correlation values measured the repetition. Since 2.5.0 the speed measures
place each repeated frame on the straight line between the pictures around it
(`anchored_path.fill_repeated_frames`). Only runs of one or two repeated frames are
filled; a longer still run is a hand that is really still and is left as tracked.
The columns are listed in `docs/KINEMATICS_FIELDS.md` ("Repeated frames").

**What is not affected.** Reach start, apex and end frames, positions, extension, paths
and their lengths, straightness and mean speeds, and every value in pixels or
millimetres that is not a speed. The segmenter counts frames; its fps argument
(always 60) only turns its anomaly limits, written in seconds, into frames, and 60 is
what the videos are.

**What happens to filed videos -- read before deploying.** The extractor is version
2.5.0 and no older version is compatible. Deploying this code and declaring
`kinematic_extractor: 2.5.0` in `pipeline_versions.json` go together: the declaration
makes the version scan mark every filed Pillar video for a kinematics recalculation,
and code stamping 2.5.0 while the declaration still says 2.4.0 makes every newly filed
video read as out of date. Until the recalculation finishes, `extractor_version` on a row
says which time base its seconds use.
A filed video whose recalculation would change anything but its measurements is held
for a person instead of re-decided (next section).

## a recalculation re-runs no algorithm and no triage, and never re-asks a person's answer

**The rules.** Only the calculations that changed are recalculated, without re-running the four
algorithm steps or the triage. And a segment whose boundaries, causal reach and outcome have all
already been reviewed by a person never, under any condition, requires a person to look at it again.

**What a version bump now does, by what changed.** The version scan marks a filed video
'outdated' with the earliest stage whose version changed (`reprocess_scope`). The re-run then:

| What changed | Recomputed | Quality triage and hand-score check | Review gate |
|---|---|---|---|
| Only the kinematic extractor (scope `kinematics`) | feature extraction only | **skipped** | runs; asks only about segments no person answered |
| A saved review the filed kinematics have not applied yet (also scope `kinematics`) | feature extraction only (it applies the review) | **skipped** | runs; same |
| Outcome detector (scope `outcome`) | outcomes, reach assignment, kinematics | run | runs |
| Reach detector (scope `reach`) | reaches onward | run | runs |
| Segmenter, or a new pose (scope `segmentation` / `full`) | everything | run | runs |

The quality triage and the hand-score comparison judge the four algorithms' outputs; when none
was recomputed they are not run again. The watcher log says "filed video, re-run for 'kinematics'
only ... no quality triage, no hand-score check", and the watcher database gets a `triage` step
marked `skipped`.

**Ground truth beside the video is an answer the gate now sees.** The gate and
`mousereach-route-to-queue` read ground truth through one function,
`triage_status.gt_resolved_segments`, which now looks in the video's own folder (the processing
folder of a run, or the video's results folder) before the corpus-wide index. Before this, only the index
was read. It is built once per watcher process, so ground truth copied into the processing folder
by a re-run was invisible, and videos whose open segments ground truth had answered were sent
back to a person.

**Still open, waiting on a decision.** (1) A filed video with a segment NO person ever answered
(the algorithm's own "triaged" outcome, filed before the gate existed or before the question was
answered): the gate still sends it to triage on a kinematics-only re-run, as it always has. Two
later changes start such a re-run in more cases, and each of them reaches this same gate: a review
saved for a filed video that has no processing manifest, and ground truth saved or changed after
filing (both described under their own headings below). So until the decision is made, a
filed video with a never-answered segment can be taken back to triage by either of those too, not
only by a version change. Nothing about what the gate does was changed by them. (2) A
saved answer the matching code sets aside because its causal reach lies outside the frames it
records, or because two saved answers for the same frames disagree (`index_review_by_segment`):
those segments still count as unanswered. The code that sets them aside says why -- a review-tool
fault once filed answers under the wrong segment -- so whether such an answer settles its segment
is a decision for the lab, not a guess for the code. (3) `mousereach-route-to-queue --recheck`
("are you sure?") still reopens a person's answer on purpose when someone asks for it. (4) The
queue's release check still reads ground truth from the index only, so a triage bundle holding
ground truth that answers every open segment is not released by it yet.

**When every check still runs:** a new video; a video coming back from a review queue (it
resumes just after the step that sent it (resume_stage), with every later check); a video held for its hand scores and picked again; a
filed video whose re-run had to remake any of segmentation, reaches, outcomes or reach assignment
(including a reused output that turned out to be missing); a video never filed (no
`archived_at`); and a video whose filing the watcher cannot read.

**A retry or a restart keeps the scope (see "a filed video's re-run keeps where it starts through a retry or a restart").** A watcher killed in the middle of a kinematics-only re-run, or a re-run that failed and was retried, does not run the video again through every stage and every check: the start stage is read back from the row.

**Where it lives.** `filed_rerun_reuses_analysis` in `watcher/orchestrator.py` (the rule and its
reasons), used by `ProcessingOrchestrator._run_pipeline`; `gt_resolved_segments` in
`review/triage_status.py`; tests in `tests/test_filed_rerun_skips_checks.py`.

## sending videos back for a new pose when the pose itself is not trusted

**The problem.** The re-pose round trip (`watcher/repose.py`, section 5 and the notes on the re-pose request)
asks a graphics-card machine for a new pose only when the DECLARED MODEL changes, and every one of
its decisions goes by the scorer name in the pose file. A pose made with the declared model by a
machine whose poses the lab decides not to keep -- for example a CPU-based pose pool, whose poses are close to but not identical to a graphics card's --
carries the declared scorer. So the version scan calls such a video current and never marks it;
and if someone marked it by hand, the publish and adopt steps would find the declared-scorer pose
still sitting in the posed folder or the results folder, treat it as "the new pose", and re-run the
analysis on the very pose that was to be replaced, with no graphics card involved.

**The command.** `mousereach-repose-videos --ids <file> --label <name> --reason <text> [--dry-run]
[--limit N] [--report <file.json>]`, run on the processing server. For each video, in this order:

1. Every live copy of the pose is moved out of every place the round trip looks: the results folder
   in Analyzed (and the same cohort folder of any `DLC Model N` tree), the review bundle if the
   video is held in triage or deep review, and the copy in `Processing/Posed`. The pose and every
   output computed from it (segments, reaches, outcomes, assignments, triage verdict, features,
   processing manifest) go to `Analyzed/Archive/<label>/` by the normal checksum-verified supersede
   move. **Why a separate archive folder:** the distrusted pose has exactly the same file name as
   the pose that replaces it; in the usual `DLC Model N` folder the two would be indistinguishable
   later.
2. It checks that no pose of the video is left in any of those places. If one is, the video is left
   as it is and reported "incomplete"; its row is NOT marked.
3. Only then is the row marked 'outdated', scope 'full', with the reason as its `mark_reason`. The
   reason is what keeps the version scan from un-marking a row whose versions compare current.
4. It writes the re-pose request into `Processing/Repose_Queue/`, naming the video file a
   graphics-card machine should copy.

A run that stopped after a held bundle was parked is finished by running the command again: it
works from `Processing/Repose_Queue/_parked/<video>/`. The row may by then be 'failed' ("re-run
impossible: no pose and no video found": the server's re-run looked for a pose and a filed video
and the video is in the parked folder). Such a row -- failed, video in the parked folder, no
request out, no bundle in a review queue -- is taken too: it is forced from 'failed' to 'outdated'
with scope 'full' (logged as a bypass with its reason, failure count set back to 0) and the
request is written. Any other failed row is refused.

**The video file is never archived or deleted.** A filed video's mp4 stays in its results folder
beside any human review, and the request names it. A held video's bundle is renamed, as one folder,
to `Processing/Repose_Queue/_parked/<video>/` (the video and the queue's notes are what is left in
it), the posed folder's duplicate mp4 goes to `_parked/<video>/posed_copy/`, the server's claim on
the posed copy is released, and the request names the parked mp4. **Why parked there:** a
graphics-card machine may not read from the posed folder (it is the server's intake) and the review
queues are not searched for videos, so the request must name a file somewhere else on the shared
drive; the request queue's own folder keeps everything about a re-pose in one place. Nothing reads
subfolders of the request queue as requests.

**Refused and left untouched:** a held video with a saved human review, deep-review clearance,
ground truth or a person's cuts in its bundle (a person is working on it); a row in any state other than archived, triage or
deep_review, or no row; a video whose request is already out; a bundle still being routed into a
queue. `--dry-run` prints what would move where and changes nothing.

**From there the existing round trip carries it unchanged:** a graphics-card watcher claims the
request, copies the video, poses it, stages the pose in `Processing/Posed`; the server adopts it
(scope narrows to 'segmentation', pose path recorded) and re-runs segmentation, reaches, outcomes
and kinematics on it, then the hand-score check, the review gate, and filing or triage. A filed
video's human review is applied again by the extractor (segments matched by frames; the causal
reach by its reach number in the old reaches file -- after a re-pose that renumbers reaches, check
that reach by its frames).

**A held bundle leaves its queue in one rename.** The command does not move the pose and outputs out of a held bundle while the bundle still sits in the triage queue: the watcher's review-return scan would read such a half-emptied bundle as "segmentation failed" and move the rest of it into deep review in the middle of the run. The bundle is renamed, as one folder, to `Repose_Queue/_parked/<video>/` before anything is moved out of it. The rename runs under the claim the scan itself takes (`Processing/Review/.return_claims/<video>.claim`, held as `<host>-repose`), so the queue only ever holds the whole bundle or nothing. If the scan holds the claim, the video is refused for now. A run stopped after the rename finishes from the parked folder when it is run again. Tests are in `tests/test_repose_videos.py`.

**A parked bundle is seen while it waits, and cleared after.** During the round trip
`Repose_Queue/_parked/<video>/` holds a held video's only copy. The Pipeline Dashboard lists it as
"Parked, waiting for a new pose" (stage `parked_for_repose`, under "In progress"; a review queue,
the posed folder or Analyzed outranks it, so a leftover never hides the video's new place), and the
census counts it in `crop_dlc` (waiting for a pose) with the folder recorded as the root
`repose_parked`. `mousereach-reconcile` already named it. After the round trip the folder is a
leftover, and nothing removed it: a later re-pose of the same video was refused while it existed.
Now `repose_videos.clear_parked` deletes it once the re-run has ended and the video's current copy
is verified: no request out, the row filed ('archived'/'crystallized') or held ('triage'/
'deep_review', with that queue's bundle holding the video), the parked mp4 and `posed_copy` mp4 the
same size and SHA-256 as that copy, and no file in the folder but the video and the old queue's two
notes. Anything else keeps the folder (the lab's rule for machine leftovers: deleted once a current
copy is verified, never set aside; anything that may be a person's work is never deleted). It runs
on the processing server by itself (`ProcessingOrchestrator._maybe_clear_finished_parked`: at most
5 folders an hour, because each check reads two videos in full; a folder kept for a reason is
looked at again a day later), in `mousereach-repose-videos` when it meets an old parked folder, and
on demand with `mousereach-repose-videos --clear-finished [--dry-run]`. Still open: a re-pose run
that stops after parking leaves the row saying 'triage'/'deep_review' while the bundle is parked;
reconcile names it ("the re-pose run stopped part way"), and running `mousereach-repose-videos`
again for the video finishes it. Tests: `tests/test_parked_repose_is_seen_and_cleared.py`.

**The re-run takes the video from the posed folder when there is no filed copy.** A held video has no results folder holding its mp4. The re-run copies only DLC files from the posed folder, so a held video re-posed this way would run without a video, and the triage bundle it routed would have none for the reviewer to open. `_reprocess_copy_set` (`watcher/orchestrator.py`) adds `<video>.mp4` from the posed folder, then from `Repose_Queue/_parked/<video>/`, whenever no other folder supplied one. A filed copy still wins. Tests are in `tests/test_reprocess_copy_set.py`.

**What it does not do.** It does not touch the database integration: rows already imported from a
filed video's old results stay until the re-run is filed and imported, which replaces them. The
parked folders are left after the round trip closes; they hold duplicates of videos that have been
re-filed or re-queued.

**Where it lives.** `watcher/repose_videos.py` (`plan_and_move`, `main`); tests in
`tests/test_repose_videos.py`, including one that fails if the row is marked while any copy of the
pose is still in place.

## kinematics that are not the true result are not written

**What a person sees.** A video whose kinematics would not be its true result is held, not filed:
its row goes to `failed` with an error starting `not filed: no kinematics (feature extraction
failed: kinematics not written: ...)`, followed by each problem in words. The problems are:

- a copy of the person's review (`<video>_causal_review.json`, in Processing, a review queue, the
  filed folder or the durable review store) could not be read -- the message names the file;
- the video's ground-truth file could not be read -- the message names the file;
- applying the person's answers (the truth layering) failed;
- the reach assignment file (`<video>_reach_assignments.json`) is there but could not be read;
- a reach's extended measures could not be computed -- the message names the reach and its frames;
- the reaches file and the pellet outcomes file do not describe the same pellets: the outcomes file has a pellet the reaches file has no segment for, a reach segment
  before the last pellet has no outcome, more than one reach segment comes after the last
  pellet, a file has no segment list, or a segment number is missing or listed twice. The
  message names the pellets and ends "re-run the video from reach detection". The two files are
  matched pellet by pellet by their segment number (`pair_segments_by_number`); matching by position would instead measure a pellet's reaches against another
  pellet's outcome with nothing said. The reaches file's one extra last segment (after the last
  cut, not a pellet) is normal and is left out, as before. A retry gives the same answer: the
  files have to be made again (`mousereach-watch-reprocess <video>` re-runs it from the start).

No `<video>_features.json` is written (an existing one is left as it was). The same happens when
the kinematics are made by hand (`mousereach-grasp-analyze` or the Run All Steps tab): the command
reports the error and writes no file.

**Bring-current too.** The bring-current routine (`reprocess_video_to_current`
with `finalize=True`) refuses to finalize a clean video whose features file was not made ("cannot
finalize: no kinematics were made for this run"); the filed results stay as they were.

**A person's exclusion can leave a segment without a measured causal reach.** When the reach a
person excluded in the ground-truth tool is the segment's causal reach, the segment keeps
`causal_reach_id` naming a reach that now appears only in `reaches_left_out`, and no measured reach
in the file is marked causal. A reviewer's ignore window does the same on master. The file says so
rather than naming a different reach in its place.

**What happens next.** The failed-video retry runs it again, like any other kinematics failure
(below). A torn file usually means it was being written at that moment, so a retry often succeeds.
If it keeps failing: open the named file. A review or ground-truth file that is truly broken is
restored from its other copy (the durable review store keeps one of every review) or saved again
from the review tool; then `mousereach-watch-reprocess <video>`.

**The archive step checks the file too.** A features file in which a reach carries
`_extended_features_error` (written by an older extractor) is not filed: the row goes to `failed`
with an error starting `not filed: a reach's measures could not be computed`, naming the pellet and
reach, and is retried the same way (`refuse_filing_with_failed_measures`, `orchestrator.py`).

**The review stamp.** The processing manifest's `applied_review` names the review these kinematics
applied only when the extractor confirms it read every copy of the review
(`FeatureExtractor.review_applied`); otherwise no review is stamped, so the version scan still
counts the review as not yet applied.

**Why.** Before, each of these printed one line and the extractor carried on: with the algorithm's
answers in place of the person's, or with a reach whose 165 extended values were missing. The
features file was written, the review was stamped as applied, and the video was filed -- done for
good with the wrong numbers. (`KinematicsProblem`, `kinematics/core/feature_extractor.py`; test
`tests/test_kinematics_problems_hold_the_video.py`.)

## a video is filed only with its kinematics

**What a person sees.** A video whose kinematics could not be made is NOT filed into Analyzed. Its
row goes to `failed` with an error message that starts `not filed: no kinematics` and says why
(the extractor's error, or which input file was missing). Its files stay in the local Processing
folder. `mousereach-watch-status` lists it among the failed videos with that message.

**What happens next, with nobody doing anything.** On the processing server the failed-video retry
(see the update "failed videos are retried" above) runs it again once its wait is over, up to
`watcher.max_retries` times. If the kinematics work on a retry, it is filed as normal. If they keep
failing, it stays `failed` for a person: fix the cause, then `mousereach-watch-reprocess <video>`.
On a GPU machine with `also_process` true a failed video waits for a person in the same way.

**What counts as "no kinematics".**
- Pillar trays: the reaches file or the pellet-outcomes file is missing (kinematics never ran), or
  the feature extractor raised. As described in "kinematics that are not the true result are not written" below, the extractor also raises -- and writes nothing -- when a person's answers
  could not be applied or a reach's measures failed.
- Easy and Flat trays: the session file (reaches and attention) could not be written, including
  when there is no reaches file.

**Why.** Filing means done for good, and `<video>_features.json` is what the database takes from
the filed folder. Before this, a failed extraction was only a warning: the video went on to
`processed` and was filed with no features file, i.e. filed as finished with no kinematics.

**A pellet left undecided is not filed either.** The archive step also reads the features file it
is about to file. If a Pillar video's file still holds a pellet with no decided outcome (the
algorithm's `triaged`, an older tool's `uncertain`, or none), the video is not filed: its row goes
to `failed` with an error starting `not filed: a pellet is still undecided in its kinematics`,
naming the pellets. The same retry as above runs it again, through the review gate, which holds it
in triage if the pellet really is open; if it is refused after the last retry it stays `failed`
for a person (`mousereach-watch-status` lists it). A re-run of a video that is already filed and is
refused this way leaves the filed copy as it was. Easy and Flat trays are never checked (no outcome
is computed for them). **Why:** the gate and the kinematics read a person's answers separately; when
they disagreed (the gate saw ground truth beside the video that the kinematics did not), the gate
passed the video and the algorithm's `triaged` was filed and exported as the pellet's outcome. The
check sits where the file is filed, so no later disagreement between two readers can file an open
question. (`refuse_filing_with_undecided_pellet`, `orchestrator.py`; test
`tests/test_filing_refuses_undecided_pellet.py`.)

**The archive step checks too.** Before it moves anything, the archive step (both
`_archive_to_nas` on the server and `_archive_locally_processed` on a GPU machine) refuses a video
whose results folder holds its files but no `<video>_features.json`, and marks it failed the same
way. Why a second check: a row can reach `processed` other than by a fresh run (a person's reset,
an interrupted filing put back at startup). Not refused: a run whose features file was already
filed by an earlier, part-way attempt (see the next update), and an empty folder (the archive step
reports that itself).

**Where it lives.** `watcher/orchestrator.py`: `BaseOrchestrator._make_features` (one kinematics
step for both machine roles), `_hold_without_kinematics`, `refuse_filing_without_features`;
tests in `tests/test_filing_requires_kinematics.py`.

## filing is recorded before the files move; a filed run is never marked failed

**Before.** The archive step moved the files into Analyzed and only then wrote the row's state
(`processed -> archiving -> archived`, back to back). If the watcher died between the move and
those writes, the row stayed `processed` with the files already filed; the next attempt found
nothing in Processing ("No files found in Processing/") and marked a filed video `failed`.

**Now, on both machine roles:**
- `archiving` is written before anything moves. A row left in `archiving` therefore means "a
  filing attempt was interrupted"; the next watcher start puts it back to `processed` (startup
  reclaim, as before), and so does the next run a person starts (see "a run started by hand puts
  back what an interrupted run left mid-step").
- A failed attempt that leaves the files in Processing (a file in use, the share gone) puts the
  row back to `processed` and backs off as before, so it is tried again. (`archiving ->
  processed` is a legal transition for exactly this.)
- When an attempt finds nothing left in Processing, it looks in the video's filed folder. If
  that folder holds the video and a `<video>_features.json` at least as new as the row's
  `processing_started_at`, those are this run's results, filed by the interrupted attempt: the
  row is recorded `archived` (with the usual clean-up of the posed copy and the claim). Only when
  nothing of this run is filed is the row marked `failed` for a person, as before.

**How "this run" is recognised.** Every run writes a fresh features file after the row entered
`processing`, and filing keeps a file's modified time. An earlier generation filed before this run
started is older than the stamp and does not count. Anything unreadable counts as "not filed".

**Where it lives.** `watcher/orchestrator.py`: `filed_this_run`, `_archive_to_nas`,
`_archive_locally_processed`; `watcher/db.py` `VIDEO_TRANSITIONS['archiving']`; tests in
`tests/test_filing_state_recorded.py`.


## a quality triage that cannot run holds the video

**Before.** The automatic quality check (the unified triage, `pipeline/triage.py`) gives the review
gate its quality verdict. When the check itself raised an error, the verdict stayed "auto
approved": the video passed the gate unchecked, went on to kinematics and was filed.

**Now (both machine roles).** When the check raises, the error is logged and recorded as a failed
`triage` step, and the gate is given the verdict `triage_failed`. The gate holds the video in the
**deep-review queue** with the routed reason `triage_failed: the automatic quality check could not
run on this video -- a person checks it`. What a person does: open it in the re-segmentation (deep
review) tools, check the video, and clear it as for any deep-review hold. Once a person has cleared
it, the gate honours that clear on later runs (the same rule as a failed quality check), so a check
that crashes the same way every time cannot bounce the video back. The return scan does not release
such a hold on its own (it only releases holds the quality check made and would no longer make).
Easy and Flat trays are never held, as before.

**No old verdict beside new outputs.** Any `<video>_triage.json` from an earlier run is removed
before the check runs, so a crash cannot leave an earlier verdict sitting with the new outputs.

**Where it lives.** `watcher/orchestrator.py` `BaseOrchestrator._run_quality_triage` (one step for
both roles); `watcher/review_gate.py` `QC_TRIAGE_FAILED`, `evaluate_gate`; tests in
`tests/test_triage_fails_closed.py`.

## Escalate and Flag Session record the move in the watcher database

*Exception, see "a login that cannot name the watcher database refuses" below: the database is not "else `<processing_root>/watcher.db`" for a processing-server login with no
`watcher.db_path` -- that login cannot name it, the move still happens, and the window says the
watcher's record was not updated.*

The review tool's **Escalate: bad segmentation** and **Flag Session** buttons move a video from the
triage queue into deep review. Moving it without the database would leave the row saying `triage` while the bundle was in deep review, so they open the watcher's own database
(`db_location.open_watcher_db_if_present`: the configured `watcher.db_path`, else
`<processing_root>/watcher.db`; never created) and record `deep_review` as part of the move
(`review_gate.escalate_to_deep_review(..., db=...)`, `route_to_queue(..., db_state="deep_review")`).
If the database cannot be opened, the move still happens, the tool says the record was not
updated, and the row catches up when the video returns. Tests:
`tests/test_escalate_records_deep_review.py`.

Since then, three more rules hold for these moves (REVIEW_TOOLS.md, "When the window will not
move a video", says what the reviewer sees):
- **A move out of a queue takes the bundle claim.** `route_to_queue` takes the per-video claim the
  return scan takes (`.return_claims`, re-entrant per thread) whenever its source is a queue
  bundle; `escalate_to_deep_review` and Flag Session hold it from setting an old clear aside to
  the end of the move. While another process or machine holds it, `BundleBusyError` (a subclass
  of `AlreadyInQueueError`) is raised before anything moves, so the watcher's existing "refused,
  wait and run again" handling applies. Tests: `tests/test_queue_moves_take_the_bundle_claim.py`.
- **A database that could not record the move is reported.** `route_to_queue(..., report={})`
  fills `state_recorded` and `state_note`; the buttons add "the watcher's record was NOT updated"
  to their message. Tests: `tests/test_queue_move_reports_unrecorded_state.py`.
- **Nothing moves when the answers did not save, or when no bundle is paired.** A failed save
  stops Escalate and Flag Session as it stops Clear; Browse and a failed load leave no bundle
  paired with the window, and with no bundle Flag Session writes no session note at all (it used
  to fall back to the opened video's own folder). The window keeps the queue folder apart from
  the bundle (`_queue_pending_dir`), so "Save Review + Next Video" still walks the queue after
  Browse or a failed load, skipping the bundle that failed. Tests: `tests/test_move_buttons_stop_when_save_fails.py`,
  `tests/test_browse_after_bundle.py`.


## a crystallized video is never moved

`mousereach-crystallize` locks filed videos for a publication (watcher state `crystallized`). Their
filed results must stay exactly as published. Before, several paths forced their way through the
lock: `mousereach-route-to-queue` (its "in flight" check did not include the lock), the gate's
`route_to_queue` (it forced the queue state when the normal transition was refused), the review
return (it forced `processing` on any row) and the version scan's mislabel divert.

**Now every one of them refuses before anything moves:**
- `route_to_queue` raises `CrystallizedError` when the watcher database says the video is
  crystallized; nothing is moved or written.
- `mousereach-route-to-queue` reports such a video as `lock` (`"locked": true` with `--json`),
  with a message naming the lock. It is not counted as a failure in the exit code.
- The review return and the release of a lifted quality hold leave the bundle where it is and log
  the refusal (the return is tried again hourly, so it shows in the log until a person acts).
- The version scan's mislabel divert logs the refusal and leaves the filed results.
- `mousereach-watch-process-animal` skips a crystallized video ("already crystallized").
- `mark_failed` and `mark_unresolvable` refuse a crystallized row too: they raise
  `CrystallizedError` and leave the row (state, error message, error count) unchanged. So an
  error in any handler cannot turn a locked video into a failed one that the retry work would
  pick up, or into an unresolvable one that the pipeline re-drives when a file turns up.
- `force_state` itself will not take a row out of `crystallized`; only the unlock command
  (`mousereach-uncrystallize`) may, and it says so explicitly (`unlock_crystallized=True`). A
  dashboard "Re-run" on a locked video shows "Could not mark it: ... is crystallized".
- `mousereach-repose-videos` already refused anything not archived or held.

**What a person does** to put a locked video through review again: unlock it with
`mousereach-uncrystallize`, then route it. **Limit:** the lock lives in the watcher database of the
machine where `mousereach-crystallize` ran; a command run against another machine's database does
not see it.

**Where it lives.** `watcher/db.py` (`CrystallizedError`, `crystallized_refusal`, `force_state`),
`watcher/review_gate.py` `route_to_queue`, `watcher/route_cli.py`, `watcher/review_return.py`,
`watcher/reprocessor.py`, `watcher/cli.py` (process-animal); tests in
`tests/test_crystallized_never_moved.py`.

## a GPU node poses only a file it holds; process-animal claims what it copies

**Pose step.** A GPU node finds the video for a `dlc_queued` row by name, and that search also
looks at the top of the shared singles folder (`Unanalyzed/Single_Animal`). DeepLabCut writes its
pose beside its input, so a row with no copy in the node's own DLC queue (after cross-node
recovery, or a hand retry) was posed in place in the shared folder, unclaimed: another node could
claim and pose the same video at the same time. The pose step (`_process_single_dlc`) now poses
only a copy in this node's DLC queue or in its own claim folder
(`Single_Animal/.inflight/<this node>/`). Otherwise nothing is posed and the row becomes
`unresolvable` with a reason saying where the copy was:
- an unclaimed copy at the top of the shared folder: the reason starts "in the shared singles
  folder for any node to take", which the singles intake re-drives -- the next scan claims the
  file properly (moves it into the node's claim folder) and copies it into the DLC queue;
- a copy in another node's claim folder, or anywhere else: refused with the reason; a person
  looks (`mousereach-watch-unresolvable --list`).

**`mousereach-watch-process-animal`.** It claims each single for this machine first, so two nodes cannot pose one video (the same claim the watcher's own intake takes) and copies from the claimed file. A
single it cannot claim -- another machine took it meanwhile, or a program has it open -- is skipped
("could not claim it in the singles folder"). A copy that fails gives the single back to the
shared folder. The watcher on the same machine keeps the claim alive and removes the claimed copy
once the video has moved on, as for its own claims.

**Where it lives.** `watcher/orchestrator.py` `DLCOrchestrator._not_held_for_pose`,
`_process_single_dlc`; `watcher/cli.py` `main_process_animal`; tests in
`tests/test_pose_only_claimed_files.py`.

## deep review supersedes triage

The rule: **a video in the deep-review queue is not allowed to be in the triage queue as well.**
Deep review always wins; a triage copy of such a video is emptied without losing a person's
file: what has a current copy elsewhere is deleted and the rest stays where it is, listed (see
below).

**Routing.** Every route into a review queue goes through `review_gate.route_to_queue`:
- into triage while the video has a deep-review bundle (published, or being built in
  `deep_review/.incoming/`): nothing is moved or created, the row is set to `deep_review`, the
  refusal is logged, and the deep-review bundle is returned. When the gate itself asked (a re-run
  of a video that is in deep review), that run's files are then taken out of the local Processing
  folder so the video is in one place only (`review_gate.discard_run_outputs`): the run's outputs
  are deleted (they are made again when the video leaves deep review); the video or a pose file is
  deleted only when the deep-review bundle holds the same file, and one that could be the only copy
  is set aside, never deleted, to `<processing root>/_finished_elsewhere/<date>/Processing/` (the
  folder the watcher already used for such copies); a person's file (review, ground truth, clear
  marker, hand-set cuts -- `review_routing.is_person_file`) is deleted only when the deep-review
  bundle holds it byte for byte, and otherwise stays where it is and is listed
  (`note_for_a_person`, kind `person_file_left`). A route from anywhere else (a filed folder, a
  queue) never deletes anything;
- into deep review: after the bundle is complete (its routing record lists no file that failed to
  move), the video's triage folder is emptied (`_drop_triage_copy` -> `_empty_triage_copy`): the
  video or a pose file is moved into the deep-review bundle when that bundle has no file of that
  kind (`review_routing.input_kind`); then the folder is cleared as a leftover against the
  deep-review bundle (`review_routing.clear_leftover`, see "queue leftovers" below). No review,
  ground truth, hand-set cuts or clear marker is carried into the deep-review bundle this way.
  With a failed file the triage folder is kept untouched and listed (`queue_folder_in_the_way`);
  `repair_unfinished_routes` empties it as above on every pass once the deep-review bundle's route
  is whole (its record has `finished_later` and no `failed_files` left), whoever moved the missing
  file in. A route from the video's own triage folder whose state was never written (a review
  window in a login whose settings name no watcher database: the row stays `triage`) is caught up
  first: `review_return._catch_up_route_from_triage` records `deep_review` when the routing record
  says `db_state: deep_review` and `source_dir` is `<triage>/<stem>`, so `_finish_failed_moves`
  (which acts only while the row says the video is held in the bundle's queue) can move the
  left-behind file in. Escalate and the return scan's mislabel divert are not this path: they route the
  triage bundle itself, and its review and ground truth travel with it into deep review; once a
  person saves new cuts there, each answer in that review given before the save follows its
  frames, or its pellet is asked again (REVIEW_TOOLS.md, "After a re-cut the answers follow their
  frames").

`mousereach-route-to-queue --queue triage` checks the rule before it flags any segment and
reports such a video as `deep` (`"in_deep_review": true` with `--json`); it is not counted as a
failure.

**Readers.** Wherever both queues are read, the video counts as deep review only: the census
(`census/runner.py`), the dashboard folder scan (deep review ranks above triage), reconcile, the
return scan (never returns, releases or diverts such a triage copy), the triage review tool and
the Review Queues tab, the GPU node's "already held" check, the re-run's "pose only in a review
bundle" check, the archive step's queue check, the re-pose consumer (a video in deep review is
not "held in triage") and `mousereach-repose-videos` (parks the deep-review bundle).

**Where it lives.** `watcher/review_routing.py` (`deep_review_stems`, `in_deep_review`,
`superseded_by_deep_review`, and the block comment above them), `watcher/review_gate.py`
`route_to_queue`, `_drop_triage_copy`; tests in `tests/test_deep_review_supersedes_triage.py`.

## a reach assignment that fails holds the video in triage

**Before.** When reach assignment (which reach caused each touched pellet) raised, the watcher
logged a warning and went on. No assignment file was written, which switched off the gate's
"touched pellet with no credited reach" hold, so the video could reach kinematics and filing with
no causal reach anywhere.

**Now (both machine roles).** A problem holds the video at the step that has it. When assignment
raises, or cannot read its inputs, the step is recorded as failed and
`<video>_reach_assignments.json` is replaced by one that names no causal reach and carries
`"assignment_failed": "<the error>"`. Every reader then sees each touched pellet without a causal
reach:
- the gate holds the video in **triage** with the reason `reach assignment could not run (<error>)
  -- choose the causal reach for segment(s) ...`;
- the triage review tool asks a person for the causal reach of exactly those pellets;
- the return scan releases the video once they are answered, and the re-run applies the answers.
A video whose pellets were all untouched needs no causal reach and is not held. An earlier run's
assignment file is replaced as well, because it describes outcomes this run recomputed. If the
placeholder file cannot be written, the video is marked failed instead (never passed through).

**Where it lives.** `watcher/orchestrator.py` `BaseOrchestrator._hold_for_failed_assignment`;
`watcher/review_gate.py` `ASSIGNMENT_FAILED_KEY`, `evaluate_gate`; tests in
`tests/test_assignment_failure_holds_video.py`.

## files holding answers, routing records and stage outputs are replaced in one step

Several watcher steps rewrite a JSON file that already exists. Opening the file for writing empties it first, so a crash or a lost share connection part-way through would leave a cut-off file. A cut-off review is read as "no answers"; a cut-off stage output fails the next step. Each of these writes goes to a hidden temporary file beside the real one (`.<file name>.<random>.tmp`), is flushed to disk, and is swapped in with one rename (`pipeline/fsutil.py`: `write_json_atomic`, `copy_file_atomic`). Anyone reading the file sees the old complete version or the new complete version, never a mix. If Windows refuses the rename because another program has the file open, it is tried again for about ten seconds and then the step fails loudly with the old file unchanged.

The temporary name starts with a dot on purpose: the router and the archiver take every file whose name starts with the video's name, and a dot-name never matches, so a temporary file left by a crash is never carried along as one of the video's outputs. The one mover that takes EVERY file in a folder -- returning a cleared review bundle to Processing (`review_return._return_to_processing`) -- deletes such leftovers before it moves anything and logs a warning naming each; nothing would ever remove one from Processing. If a leftover cannot be deleted (held open, e.g. by a review window saving into the bundle), the return moves nothing, logs an error naming it and is retried later, so the video is never left half in the queue and half in Processing. (A bundle released to the posed folder is then cleared as a leftover, temporary files included: copies and machine results are deleted, and a person's file stays where it is with a note, listed under 'Folders left for a person' in the Review Queues tab -- see "Leftover queue folders" in docs/REVIEW_TOOLS.md. Nothing goes to `_Problematic`.) Elsewhere a leftover can be deleted by hand.

Where this applies on the watcher side:

- **Returning a cleared review bundle.** Before the bundle is emptied, its review is MERGED into the durable copy in `review_records/reviews/` (`review_return._ensure_durable_review`, `causal_review_io.merge_review_into`); nothing is copied over by file time. For each pellet the newest statement a person made about its frames in either copy wins (an answer, or an "are you sure?" recheck); answers about frames the current cuts do not have are kept under `unmatched_answers`. A record's other fields (a "this segment is really pellet N" mislabel above all) are filled in from the other copy only when that copy's record is not older than the one chosen, and a mislabel is dropped when a newer answer about the same frames leaves it out. When the durable copy is the newer save, its own top-level fields (reviewer, time, notes) are kept. Before the durable copy is replaced it is backed up to `Analyzed/Archive/manual_corrections/<video>_causal_review.json.before_return_merge_<time>.durable`; if no backup can be made, the durable copy is left exactly as it was. A merge that changes nothing writes nothing. A failure is logged and the return goes ahead; the earlier durable copy stays complete.
- **Routing a filed video back to a queue** (`mousereach-route-to-queue`). Flagging segments rewrites the video's `<video>_pellet_outcomes.json`, and `--recheck` rewrites its review files after copying each to `Archive/manual_corrections/<name>.before_recheck_<time>.<travelling|durable>` (`route_cli.flag_segments`, `route_cli.reopen_answered`). Both replace the file in one step. If the write fails, the command stops with an error, the file is exactly as it was, and the command can simply be run again.
- **Stamping the quality verdict.** After the automatic quality check, its verdict (`validation_status`, `triage_reason`) is written into `<video>_segments.json`, `<video>_reaches.json` and `<video>_pellet_outcomes.json` (`orchestrator._run_quality_triage`). Each of the three is replaced in one step; a crash mid-stamp would otherwise leave a cut-off stage output -- the video's actual results. Before stamping, any temporary file an earlier crashed stamp left beside these three is deleted. A stamp that fails is logged and the file keeps its earlier content, as before.
- **Keeping the hand scores with the video.** The sheet's scores for the session are written into `<video>_pellet_outcomes.json` under `hand_scores` (`hand_scores.record`). It uses the shared writer: a dot-named temporary file (a name starting with the video's would let a leftover be carried along by the router and the archiver), flushed, rename retried while the file is held. A failure holds the video.

## a filed video's re-run keeps where it starts through a retry or a restart

**Before.** The version scan marks a filed video 'outdated' with the stage to start from
(`reprocess_scope`, see the table under "a recalculation re-runs no algorithm and no triage"). That
start stage then travelled only inside the one run the watcher started for it. If that run failed
(the kinematics step itself, say), the failed-video retry an hour later picked the bare row; if the
watcher stopped mid-run, the next start picked the 'processing' row the same way. Both ran with no
start stage, so a filed video whose only change was its kinematics was re-run through all four
algorithms, the quality triage and the hand-score comparison -- and could be sent back to a person
for a question already answered.

**Now.** When the watcher runs a video without being told where to start (the retry, a restart,
the ordinary pipeline pick), it reads the row:

| The row says | The run |
|---|---|
| `reprocess_scope` = `kinematics`, the video has been filed before (`db.last_filed_at` set), and this watcher is not holding it for its hand scores | kinematics only: no algorithm, no quality triage, no hand-score check; the review gate still runs |
| anything else (no scope, `segmentation`, `reach`, `outcome`, never filed, held for hand scores) | every stage and every check, as before |

Only `kinematics` is carried over: a run from `segmentation`, `reach` or `outcome` recomputes an
algorithm and every check runs on it anyway. The log line says "filed video's 'kinematics' re-run
resumed from its row (retry or restart)".

**When the kept scope is narrowed.** The moment a kinematics-only re-run finds it has to remake an
algorithm output after all (a copied-down output was missing), the row's scope is changed to that
stage -- `segmentation`, `reach` or `outcome` (reach assignment counts as `outcome`) -- before the
stage runs. A later pick then runs every stage and every check. WHY: the fact that this run remade
an output lives only inside the run. Without the change, a watcher restart while the video waits
for its hand scores, or a failure between the remake and the checks, would pick the video up again
as kinematics-only, find the remade output on disk, reuse it, and file it with no quality triage
and no hand-score comparison -- an output no check ever judged.

**When the kept scope is wiped**, so that it can never skip the checks for a run whose inputs have
just changed:
- the video is filed (both machine roles: the row reaches 'archived');
- a review queue returns the video (a person has just answered questions about it; its next run
  resumes just after the step that held it and goes through every check -- see "a returned video
  resumes just after the step that sent it");
- the review gate finds the outputs out of step with the cuts ("stale outputs": outcomes older than
  the segments, or reaches older than a person's boundary correction). The video stays in
  'processing' and its next pick recomputes from segmentation; without the wipe it would reuse the
  same out-of-step outputs and meet the same answer on every pick;
- the row enters any state outside its re-run. The scope means something only while the row is
  'outdated', 'processing', 'failed' (waiting for its retry), 'processed' or 'archiving'; entering
  any other state -- triage, deep review, a quality hold, 'dlc_complete', 'unresolvable', or
  'archived' (including a filed video put back after its re-run failed for good) -- clears it, and
  so does a person's `mousereach-watch-reprocess` reset of a failed video to an earlier state.
  WHY: a scope that outlived its re-run on such rows would be read back as 'kinematics' by a later, unrelated run (a quality-hold release, an intake), which would skip every algorithm, the quality triage and the hand-score comparison on outputs nobody had re-checked.
- the row enters its re-run's states from OUTSIDE them without being given a scope. A scope is
  carried only between 'outdated', 'processing', 'failed', 'processed' and 'archiving'. A row
  that comes into one of them from a review queue, 'unresolvable' or 'archived' starts with no
  scope, unless the step that moves it gives one (the version scan and Re-run always do). This
  holds for every way a row changes state, a video marked failed while it sits in a review queue
  included. WHY: rows written by older code still carry a scope in those outside states; without
  this, such a row marked 'failed' or 'outdated' would bring its old 'kinematics' into the very
  states where it is read back.

**Rows left with a scope by older code** need no manual repair. They cannot be read back (the last
point above), and every program that opens the watcher database clears them, the first time one
does and never after. The clearing cannot be undone from the database, and it is done by
whichever program happens to open the database first, so it is written down before it happens.
In that program's log, in this order:
1. "Clearing a leftover re-run scope on N row(s) that are not in a re-run -- per state: archived:
   A, triage: B, ..." -- how many, and how many in each state;
2. one or more lines "Leftover re-run scope being cleared: <video> (<state>) = <scope>; ..." naming
   EVERY row and the value it held (forty rows to a line);
3. then the rows named are cleared -- only those -- and
4. "Cleared a leftover re-run scope on N row(s) that are not in a re-run".
To put a value back by hand, the lines of step 2 hold everything needed; nothing reads a scope in
those states, so there is no reason to. If the database is locked at that moment, the clean-up
waits for the next open.

**If the database was locked when a program opened it.** Two columns this change added to the
watcher database (`resume_stage`, `held_at_step`) are created when a program opens the database.
A database locked at that moment refuses, and the log says "column(s) ... could not be added".
Nothing has to be done: the program adds them again at its next state change, and until it can,
its state changes go through without them (as they did before the columns existed).

**For an operator.** Nothing to do. A filed video that is being re-run for its kinematics and shows
'failed' in `mousereach-watch-status` is retried after an hour as a kinematics-only run, as the
status line "retrying after a failure" says.

**Where it lives.** `kept_rerun_start_stage` in `watcher/orchestrator.py` (the rule and its
reasons), read by `ProcessingOrchestrator._run_pipeline`; narrowed there (`scope_for_recomputed`)
before a stage is remade; the scope is wiped in
`ProcessingOrchestrator._gate_held`, at filing in `_archive_to_nas` (both roles) and in
`review_return._return_to_processing`, and on every other state change by `WatcherDB.update_state`,
`force_state` and `reset_failed` (`watcher/db.py` `REPROCESS_SCOPE_STATES`). Tests in
`tests/test_filed_rerun_skips_checks.py` and `tests/test_rerun_scope_ends_with_its_round.py`.

## a stage whose version was never recorded starts the re-run at that stage

**Before.** A filed video's processing manifest can lack a stage's version ("not recorded":
`not_run`, `unknown`, empty). The version scan counted such a video as out of date, as it should,
but chose the start stage from the stages that ran at an OLD version only. A manifest whose only
gap was the kinematics version therefore gave an empty list, and an empty list means "start at
segmentation": all four algorithms, the quality triage and the hand-score comparison were run
again on a filed video, and it could be sent back to a person. A stale reach-assignment version
did the same, because assignment had no start stage in the scan's map.

**Now.** A stage that was never recorded counts like a stale one, at its own stage, and the re-run
starts at the earliest stage either list names:

| Out of date or not recorded | Re-run starts at |
|---|---|
| segmenter | segmentation |
| reach detector | reach |
| outcome detector, or reach assignment (it is recomputed with the outcomes) | outcome |
| kinematic extractor only | kinematics (no algorithm, no quality triage, no hand-score check) |

`mousereach-version-check` lists a not-recorded stage as `<stage> (not recorded)` beside the stale
ones, so the reason a video is marked is visible.

**Where it lives.** `watcher/reprocessor.py` (`_STAGE_FOR_COMPONENT`, `earliest_stale_stage`, the
mark side of `ReprocessingScanner.scan`). Tests in `tests/test_version_scan_start_stage.py`
(including one that fails if a stage tracked in `pipeline/manifest.py` `TRACKED_STAGES` has no
start stage).

## a review saved for a filed video with no processing manifest reaches its kinematics

**Before.** The version scan skips a filed video that has no processing manifest (it has no
versions to compare) and counts it as `no_manifest`. It skipped it before looking for a saved
review, so a person's answers saved for such a video never reached its filed kinematics.

**Now.** For a filed video with no manifest the scan still asks whether a saved review is waiting
to be applied (the same check as for every other video; without a manifest it compares the
review's time with the filed features file, and a review with no features file at all counts as
waiting). If one is waiting, the video is marked 'outdated' for a **kinematics-only** re-run
(listed as `human_review, no manifest`), and the re-run writes a manifest, so from the next scan on
the video's versions are compared like any other. A review that says a segment was mislabelled is
sent to deep review instead, exactly as for a video with a manifest. A video with no manifest and
no waiting review is still only counted (`no_manifest` in `mousereach-version-check`).

**Only when the scan could list the archive.** If this pass's one listing of Analyzed failed (a
network hiccup), every filed video looks as if it had no manifest and no features file, and each
one with a saved review or ground truth would be marked for a re-run it does not owe. So on such a
pass a video with no manifest is only counted (`no_manifest`), never marked, and filed ground truth
is not looked at at all; the next pass that lists the archive judges it properly.

**Where it lives.** `watcher/reprocessor.py` (`ReprocessingScanner.scan`,
`_mark_kinematics_rerun`). Tests in `tests/test_version_scan_start_stage.py`.

## ground truth saved after filing re-runs the video's kinematics

**Before.** The version scan re-ran a filed video's kinematics when a saved causal review was not
the one its kinematics had applied. Nothing did the same for ground truth
(`<video>_unified_ground_truth.json`): ground truth saved or changed after a video was filed
reached its features only if some other reason happened to re-run the video.

**Now.**
- When kinematics are made, the feature extractor looks for the video's ground truth **beside the
  run first** (the processing folder; a re-run copies the filed ground truth down there), and only
  then in the ground-truth index. WHY: that index is built once per watcher process, so in a watcher
  that has been running for days it does not know a file copied down for a re-run -- and the re-run
  then made the kinematics without the very ground truth it was started for.
- The processing manifest then records, by content, the ground truth the extractor **actually
  applied**: `applied_ground_truth` = `{file, last_modified_at, sha256}`; `null` when it looked and
  found none; no entry at all when the extractor could not say (its truth layering failed -- the
  older time-based rule below then decides). WHY the applied file and not "the file beside the
  run": the two differ exactly when the lookup missed, and stamping the file beside the run would
  record ground truth as applied that never reached the numbers -- the video would never be
  re-run for it.
- The version scan reads the ground-truth files in the filed folders from the same single listing
  of the archive it already makes (no extra network calls) and asks, for each, whether the
  kinematics were made with it as it is now:
  1. the manifest has the stamp: the file's content against the stamp; a `null` stamp (no ground
     truth applied) means a file filed now is owed, whatever its dates say;
  2. a manifest from before the stamp: owed. Until then the file's own
     `last_modified_at` was compared with the manifest's `created_at` (and, failing either, the
     files' modified times), and an older file counted as applied -- which is how ground truth
     that a run never found stayed out of filed results ("a person's answer is
     always applied").
- If not, the video is marked 'outdated' for a **kinematics-only** re-run, listed with
  `ground_truth` among its reasons (also for a video with no manifest). After the re-run the stamp
  matches and the video is not marked again; a later change marks it once more. A marked video
  whose ground truth is still owed is not un-marked by the scan's "versions compare current" pass.
- Recording retirement uses the same rule, so a video the scan will re-run for its ground truth does
  not count as complete for retiring its recording.

Only ground truth beside the filed video is watched; ground truth kept anywhere else does not
trigger a re-run.

**Why kinematics only, not from reach detection.** Ground truth can move a reach's frames. That is
applied by the feature extractor itself: its truth layering puts the ground truth's reaches over the
algorithm's (replacing the reach each one overlaps, adding the ones the detector missed, and -- when
the ground truth marks its reach list complete -- dropping the algorithm's others), and computes the
kinematics over the ground truth's frames (`reach_source` = `ground_truth`). Reach detection does
not read ground truth at all, so starting the re-run there would recompute the same algorithm reaches
and add nothing -- while turning a filed video's re-run into a full one with every check. Ground
truth's pellet outcomes are layered the same way. Ground-truth SEGMENT boundaries are not applied by
the kinematics step: the segmentation step applies them to an unfiled video (see
"human answers feed every later step"); a filed video's cuts are final.

**For an operator.** Nothing to do: ground truth saved beside a filed video reaches its features at
the next version scan (about every half hour). If the re-run cannot apply it, the video is offered
again on the next scan.

**Where it lives.** `pipeline/manifest.py` (`ground_truth_applied`, the one rule;
`record_kinematic_version` writes the stamp, `NOT_RESOLVED` = "could not say");
`kinematics/core/feature_extractor.py` (`extract` looks beside the run first and sets
`applied_ground_truth`); `review/truth_resolver.py` (`resolve_truth_layers(applied=...)` reports the
file it found); `watcher/orchestrator.py` `_make_features` passes what the extractor applied; `watcher/reprocessor.py` (`_index_archive`, `_pending_ground_truth`, the mark
side and the un-mark side of `scan`); `video_prep/core/collage_provenance.py`
`build_complete_stems`. Tests in `tests/test_version_scan_start_stage.py`,
`tests/test_filed_rerun_skips_checks.py` and `tests/test_ground_truth_beside_the_run_is_applied.py`
(including a ground-truth file created after the index was built, and a reach whose frames the
ground truth moves).

## a filed video whose re-run fails stays filed

**Before.** A filed video being re-run (marked 'outdated' by the version scan or a person's
Re-run) that failed was marked 'failed' like any video. After its retries it stayed 'failed' for
good, although its filed results in Analyzed were untouched and still what the database pulls.
Every status view showed it as failed, and the version scan, which looks only at 'archived' rows,
never looked at it again. A re-run that could not even start (copying its files down failed, or no
processing folder configured) was marked 'failed' too, and the retry then ran the pipeline on the
partly copied files.

**Now.** A filed video whose filed results are still in Analyzed never ends in 'failed' because of
a re-run (the one exclusion, a video `mousereach-repose-videos` took apart, is below). When its
re-run has used up its retries (`watcher.max_retries`, 3), or its working files are gone so no
retry could run, or the re-run could not start on its last try (see "A re-run that cannot start"
below), the processing watcher:
1. puts the row back to **'archived'**, keeping when it was filed (`archived_at`), and wiping its
   re-run scope and a review return's resume point (the next re-run starts afresh, with the scope
   the version scan works out then);
2. writes the reason into `error_message`, starting "re-run of a filed video failed: ..." and
   ending with the folder the failed run's working files were moved to (step 4) (the
   watcher's start-up clean-up of old errors leaves this message alone; filing the video again
   clears it), and sets `error_count` back to 0 so the next re-run has its retries;
3. logs a `reprocess` step as failed, with the reason;
4. moves this video's working files out of the local processing folder into
   `<processing_root>/_finished_elsewhere/<date>/Processing/` (moved, never deleted -- the same
   place the start-up clean-up puts copies of finished videos). When that dated folder already
   holds a file of the same name -- the video was set aside earlier the same day, by a try whose
   copy failed or an earlier failed run -- this set goes into its own sub-folder,
   `.../Processing/<video>_again_<HHMMSS_microseconds>/`, and step 2's message names that
   sub-folder. WHY: the dated folder is per day; moving a second set onto the first replaced the
   first set's files of the same name. A file that would still land on a namesake is left in the
   processing folder with a warning in the log, never moved over it;
5. lists the video in `<NAS root>/attention/<host>_failed_reruns.json`, which the Pipeline
   Dashboard's red panel shows ("needs a person"). The list is rewritten from the rows at start-up,
   after every such failure and after every version scan, so a video filed again drops off at the
   next scan.

**"Its working files are gone" means all three of these:** the video is not in the processing
folder, the file the row records as the video (`current_path`) does not exist, and the file it
records as the pose (`dlc_output_path`) does not exist. WHY all three: a video a review queue
returned can run with its video or pose left where it was, outside the processing folder. Judged
by the processing folder alone, one passing failure of such a run put the video straight back to
'archived' and parked the answers the person had just given. While any of the three is still
there, the row stays 'failed' and keeps its retries.

**The one failed re-run of a filed video that stays 'failed': it carries something a person made
that has no other copy.** Before the row is put back to 'archived' the watcher looks in the
processing folder for four kinds of file:
- `<video>_segments.json` whose cuts a person set (it says `"boundary_source": "human"`);
- ground truth: any of the video's files with `ground_truth` in its name
  (`<video>_unified_ground_truth.json`);
- the deep-review "cleared" marker, `<video>_deep_review_cleared.json`;
- a review's answers, `<video>_causal_review.json`.

Each one found is compared with the same-named file in the video's filed folder; a review's
answers are also compared with the copy in the durable review store. "The same" means the same
content, not merely the same name. If ANY of them has no identical copy, the row is NOT put back
to 'archived'. It stays 'failed', listed by `mousereach-watch-status`; nothing in the processing
folder is moved; no fingerprint is written; and the row's `error_message` gains one sentence,
"left as failed, files in place: <file names> in the processing folder was made by a person and
has no other copy". A file the watcher cannot read or compare counts as having no other copy.

WHY: each of these comes to the processing folder from a review queue, and until the video is
filed again that can be the only place it exists. Ground truth and the clear marker have no second
store at all. A review's answers normally have a durable copy, but not when no durable store is
configured or when the copy failed at the return (the return only logs that and goes on). Cuts
have none. Putting the row back to 'archived' moves every file of the video into
`_finished_elsewhere` -- a folder named for finished videos, which operators clear -- and the next
re-run copies down from the filed folder only, so the person's work would silently never be
applied and could then be deleted. (The first version of this step exempted hand-set cuts only;
ground truth, the clear marker and a review with no durable copy were moved aside with everything
else.)

A file that IS identical to its copy -- ground truth copied down from the filed folder for a
re-run, a review whose durable copy the return made -- does not keep the row 'failed': moving
that duplicate aside loses nothing.

What to do with such a video: find out why the run failed (the `error_message` and the processing
log say), fix that, and reset the video with
`mousereach-watch-reprocess --from-step processing <video id>`; the run starts again on the files
in the processing folder, the person's file among them.

**A re-run that cannot start.** Before a re-run, the watcher copies the video's files down from
Analyzed into its own processing folder. If any copy fails (usually a file locked for a moment),
or no processing folder is configured, the re-run has not started, and that is not yet a re-run
that failed for good. For EVERY such video, filed or not, the watcher:
1. moves the files THIS try copied down out of the processing folder into
   `<processing_root>/_finished_elsewhere/<date>/Processing/` (moved, never deleted; a second
   set the same day goes into its own `<video>_again_<time>/` sub-folder, as in step 4 above,
   never over the first). WHY: a partly copied set left there would be picked up by a retry and run on files that had not all
   arrived. A file that was ALREADY in the processing folder before the try is never moved. WHY:
   for a video that was never filed (a first pass that failed, then Re-run pressed) the processing
   folder holds the only copies of its video, its pose, a person's cuts and its review file, and
   the row points at them; moved aside, the next try found "no pose and no video" for files that
   were sitting in a folder named for finished videos. A copied-down file still has its original
   where it came from, so moving the copy loses nothing;
2. leaves the row **'outdated'** (it still owes its re-run) with `error_message` "re-run could not
   start (attempt N): <reason>", ending with the folder the copies were moved to, and
   `last_error_at` now. `error_count` is not touched: that is the pipeline's own retry count;
3. logs a `reprocess` step as failed, with the reason;
4. tries again after an hour (the same wait a failed video has). A try that copies everything
   starts the re-run and clears the message.
After `watcher.max_retries` (3) tries in a row that could not start, the re-run counts as failed
for good: a filed video goes back to 'archived' as described above (fingerprinted and in the red
panel) -- unless its processing folder holds something a person made that has no other copy (the
rule above), in which case it is marked 'failed' and that file stays; any other video is marked
'failed' too, with the files it had before the re-run still in the processing folder. (Still open, and the same as before this change: when such a never-filed video
already had its own older copy of the file that could not be copied, the failed-video retry can
run on that older copy.) WHY not straight back to 'archived'
on the first failed copy: an 'archived' row with the fingerprint is not offered again until the
declared versions change or a review or ground truth is saved, so one passing lock would have
parked an owed re-run indefinitely.

**A file already in the processing folder is not copied, and never deleted.** A video that failed
its first pass and then had Re-run pressed still records its pose in the local processing folder,
so its copy-down "copied" every file of the video onto itself. The copy routine
(`transfer.safe_copy`) treated the resulting same-file error as a failed copy and deleted the
destination -- which was the only copy: the video, the pose, a person's cuts and the review files
were all lost, and the re-run then could not start. Now a source that is already the destination
counts as copied (and, for `safe_move`, as moved): nothing is written and nothing is deleted.

**When the re-run is offered again.** The row also keeps a fingerprint of what the re-run was
attempted against (`pipeline_versions_hash`): the declared versions (`pipeline_versions.json`,
including `compatible_versions`), the saved review the scan would apply and the ground truth filed
beside the video. On every pass the version scan works the fingerprint out again for such a row:
- the same: the video is **not** marked again. It is counted under `failed_rerun_waiting` (named in
  `failed_rerun_waiting_videos`). WHY: the filed manifest is still out of date, so without this the
  scan would mark the video again within half an hour, the re-run would fail the same way through
  all its retries, and so on for ever -- each round a wasted run, and the video dropping off and
  reappearing in the list a person reads;
- different (the declaration changed, or a review or ground truth was saved since the failure): the
  scan judges the video as for any other filed video and marks it if it is still out of date;
- if the change makes the filed results count as current (for example a version declared
  compatible), the failure message is cleared and the video leaves the list.

A person can press **Re-run** for the video at any time; that marks it at once, whatever the
fingerprint says.

**How the watcher decides "filed".** Two things must both be true: the row has been filed
(`db.last_filed_at`: `archived_at`, or `previously_filed_at` while this re-run runs), AND the video's `<video>_features.json` and `<video>_processing_manifest.json`
are in its filed folder (`Analyzed/<project>/<cohort>/`) right now. It does not matter which run
failed: the version scan's re-run, a person's Re-run, a video a review queue returned after a
person answered its questions, or a run the gate sent back because its outputs were out of step
with the cuts (which wipes the re-run scope). WHY not the re-run scope or `archived_at` alone: a
review return and a stale-outputs gate both wipe the scope, and "filed before" means "was filed
once", not "its filed results are there now".

**A video that does not pass that test is marked 'failed'**, exactly as before, listed by
`mousereach-watch-status` for a person; its working files stay where they are, except that after
a re-run that could not start the files that try copied down have been moved aside (above):
- a video that was never filed -- a first pass that failed and had Re-run pressed, or an
  'unresolvable' row sent round again;
- **a video `mousereach-repose-videos` took apart**: that command moves the filed pose and every
  output made from it into `Analyzed/Archive/<label>/` (and a held video's bundle into
  `Repose_Queue/_parked/`) before the re-run, so nothing filed stands for it until the re-run
  files it again.
WHY: 'archived' means filed, and filed means passed every check; a video whose checked results are
not in Analyzed must never read as filed.

**A returned video's answers.** When the failed run was a review return, the person's answers are
not lost. Normally the return copied the review to the durable review store before anything
moved; then the file in the processing folder is a duplicate, it is set aside with the rest, the
durable copy stays where it is, and the fingerprint above includes that review, so changing it
offers the re-run again; until then the video is in the red panel. When the durable copy is NOT
there or is not the same -- no durable store configured, or the copy failed -- the review in the
processing folder is the only one, and the video stays 'failed' with it in place (the rule
above). The same holds for ground truth and a deep-review clear marker the return brought, which
have no durable store: they keep the video 'failed' unless the filed folder holds the same file.

**For an operator.** Seeing "re-run of a filed video failed" in the red panel: the video's data in
the database is the filed, older version and is complete (a video whose filed results were moved
away is never in this list -- it shows as failed in `mousereach-watch-status` instead). Read the reason; if it names a file that
could not be copied or a missing setting, fix that and press Re-run for the video (or wait for the
next version change). A video only waiting after a copy that failed is NOT in the red panel: it
stays 'outdated', its reason starting "re-run could not start (attempt N)", and is tried again
each hour by itself. Nothing is lost: the reason on the row (and in the red panel) ends with the
exact folder under `_finished_elsewhere` that the failed run's files, or the copies made for a try
that could not start, were moved to. Only copies of files that are also somewhere else (in
Analyzed, or a review's answers in the durable review store) and outputs of the failed run are
ever moved there by this step. A never-filed video's own files stay in the processing folder, and
so does everything of a video that carries a person's cuts, ground truth, deep-review clear
marker or review answers with no identical copy elsewhere -- that video shows as failed in
`mousereach-watch-status`, its reason naming the file, not in the red panel.

**Where it lives.** `watcher/orchestrator.py` `ProcessingOrchestrator._restore_filed_after_failed_rerun`
(with `_is_filed_rerun`, `_filed_results_present`, `_filed_rerun_gave_up`, `_working_files_findable`,
`_unfiled_person_files` (with `_unfiled_cuts_of_a_person`, `_same_content`,
`_note_person_files_kept`), `_set_aside_working_copies`, `_set_aside_destination`, `_set_aside_folder`,
`_write_failed_rerun_attention`), called from the retry bucket of `_select_work_item` and from
`_rerun_could_not_start` (with `_rerun_start_wait_over`, which the outdated pick in
`_select_work_item` uses), itself called from `_reprocess_video`; `watcher/db.py`
`FAILED_RERUN_PREFIX`, `RERUN_NOT_STARTED_PREFIX`, `clear_errors_on_archived`;
`watcher/attention.py` `write_failed_reruns`. Tests in `tests/test_failed_filed_rerun_stays_filed.py`.

## a returned video resumes just after the step that sent it

**Before.** A video a review queue returned (triage answered, or deep review cleared) went back to
'processing' with no record of why it had been held, and its run started at segmentation: all four
algorithms were run again on a video a person had just cleared, then every check. That was extra
work and extra ways to fail a cleared video.

**Now.**
1. **Every hold records which step sent the video.** When a video is moved into a review queue
   (`review_gate.route_to_queue`, used by the gate, a failed segmentation, the hand-score check,
   the Escalate and Flag Session buttons and `mousereach-route-to-queue`), the watcher row gets
   `held_at_step` and the bundle's `<video>_manifest.json` gets `provenance.held_at_step`:

   | Held by | `held_at_step` |
   |---|---|
   | anything that sends the video to deep review (re-segmentation) | `segmentation` |
   | the gate's triage: a pellet outcome or causal reach to answer | `outcome` |
   | the gate's triage because reach assignment could not run | `assignment` |

   A new hold also wipes any resume point left from an earlier round.
2. **The return writes where the run resumes** (`resume_stage` on the row), just after that step:

   | `held_at_step` | Resumes at | Remade | Kept |
   |---|---|---|---|
   | `segmentation` (every deep-review return) | `reach` | reaches, outcomes, assignment | the cuts (a person's cuts are kept as they are) |
   | `outcome` | `assignment` | reach assignment | cuts, reaches, outcomes |
   | `assignment` | `checks` | nothing | all four algorithm outputs |

   Deep review always resumes after segmentation, because everything computed from the cuts is
   remade on the new ones. A bundle routed before this record existed resumes after the step its
   queue stands for (deep review: segmentation; triage: outcome).

   **The person's answers on the SAME cuts persist, as designed.** The review file stays with the
   video. The gate counts a segment it answers as answered, and kinematics applies each answer to
   the segment whose frames it covers, on the reaches, outcomes or assignment the run remade
   (an out-of-date output, point 4).

   **After a re-cut the answers given before it follow their frames.** When a person saves new
   cuts (the segmentation fixer writes `corrected_at` and the cuts it replaced,
   `algo_boundaries`, into the segments file), an answer given before then (`reviewed_at`) counts
   on the new pellet that is the same presentation as its frames
   (`causal_review_io.answer_survives_recut`, `answer_is_same_presentation`). Every other earlier
   answer -- a merge, a split, no frames recorded, or one of two earlier answers in one pellet --
   is not used by the review window, the release check, the review gate or kinematics, is kept in
   the review file, and its pellet is asked again with the answer shown
   (`causal_review_io.index_review_by_segment`, `recut_voided_segments`). The same rule holds on
   every video and after every re-cut. Such a pellet counts as unanswered: a video sent to deep review for another reason has it open in
   Re-segmentation Review before release; a video sent for its cuts is released on Save, re-runs
   from reaches, and the review gate sends it to triage with every voided pellet that nobody has
   answered on the new cuts flagged (`answered_before_recut`, `review_gate.recut_voided_open` and
   `flag_recut_voided`). The same gate check holds a filed video run again whose review holds
   such answers, and `pipeline/reprocess_to_current` flags them the same way before it stages a
   review bundle; the routing reason in the watcher log ends "(answered_before_recut: <pellets>)".
   Such an answer is found in the pellet list or among the answers a later save kept aside
   (`unmatched_answers`). Such a pellet never takes the algorithm's call unasked.
   A triage return whose algorithm cuts are out of date or unreadable (point 4 moves its start
   back to segmentation and the segmenter cuts again) is covered by the same rule: the segmenter
   records when it cut and which cuts it replaced (`segmenter_recut_at`,
   `segmenter_recut_replaced`), and earlier answers follow their frames or are asked again.
   STILL OPEN: a segmenter run that finds no earlier segments file anywhere records
   nothing (it cannot tell a first cut from a re-cut), so answers found elsewhere for that video
   are still matched to its cuts by frame overlap.
3. **Every later step runs.** The quality triage, the hand-score comparison and the review gate
   always run on a returned video -- they come after every algorithm step -- and then kinematics.
   A returned video is never treated as a filed video's "downstream calculation only" re-run,
   even if it had been filed before.
4. **An earlier output is reused only when it is current.** Before reusing the outputs of the steps
   before the resume point, the watcher checks each one's recorded algorithm version against
   the one number of its step (`minimum_versions` in `pipeline_versions.json`, else the fixed number of the code; an output at or above it is reused whatever version is declared), and the pose the outputs
   were made from (the processing manifest that travels with the bundle) against the pose file
   this run uses and the declared pose model. The run starts at the earliest step whose output is
   missing, out of date or unreadable; a different pose means starting at segmentation. If the
   declaration or the processing manifest cannot be read, nothing is reused (start at
   segmentation). A person's cuts are exempt from the segmenter's version, as in the version scan.
   The reach-assignment file of a video held because reach assignment could not run is the
   placeholder the hold wrote (`assignment_failed`, no version); when that video resumes at
   `checks` the placeholder is kept, because the person's causal-reach answers replace it --
   re-running reach assignment would redo the step that sent the video.
5. **A retry or a restart resumes at the same point, and nothing later does**: `resume_stage`
   (with `held_at_step`) stays on the row only while the returned video's own round lasts --
   'processing', a 'failed' run waiting for its retry, and 'processed' -> 'archiving' while it is
   filed (`watcher/db.py` `RESUME_POINT_STATES`). It is wiped when the video is filed (both
   roles), by a new hold (which writes its own `held_at_step`), when the gate finds stale outputs
   (then the next pick recomputes from segmentation), when a version re-run of a filed video
   (the version scan, Re-run) starts, and whenever the row enters any other state:
   a person's reset of a failed video (`mousereach-watch-reprocess`, `reset_failed`) to an earlier
   state, a send for a new pose, 'unresolvable', 'outdated', or a forced state. Such a row's next
   run is a fresh one with every step and check. (`held_at_step` is also kept while the video sits
   in a review queue, 'triage' or 'deep_review': it is that hold's record.) WHY: a leftover resume point would make a reset or re-posed video reuse the earlier round's segmentation, reach and outcome outputs, and a pose
   redone with the same model carries the same scorer name, so the pose test of point 4 could not
   tell those outputs came from the pose that was being replaced.

The processing log shows each resumed run as a `pipeline` step `resumed`, for example "returned from
review: resumes at 'assignment'; every later step and check runs", or, when an output was out of
date, "resumes at 'outcome' instead of 'assignment' -- outcome_detector output is version 3.9,
declared 4.0".

**For an operator.** Nothing to do. A returned video takes less time than before, because the steps
before the one that held it are not redone unless something changed while it waited.

**A video waiting for its hand scores is not a returned video.** One held where it is for its
session's hand scores (it stays in 'processing') is picked again only when the scores file changes,
to be compared again. That pick reuses every output it has -- reach assignment included -- and
runs only the checks; an output that is missing is remade, with every step after it.

**Where it lives.** `watcher/resume_point.py` (the rule, `resume_stage_for`, and the currency test,
`current_start`); `review_gate.route_to_queue` and `run_gate` record the step;
`review_return._return_to_processing` (`_resume_stage`) writes the resume point;
`ProcessingOrchestrator._run_pipeline` / `_resume_point` read it; `watcher/db.py` adds the two
columns and ends them with their round (`RESUME_POINT_STATES`). Tests in `tests/test_review_return_resumes_after_the_step.py`.

## the cropper loads on a machine that is not set up yet

**Before.** The hand-run cropping code (`video_prep/core/cropper.py`, behind `mousereach-crop`, `mousereach-prep` and the Video Prep panel) worked out its default archive folder, `<nas_root>/Analyzed/Multi-Animal`, the moment it was loaded. On a machine with no `nas_root` that sum fails, so just loading the cropper -- and with it the Video Prep panel and every piece of code that imports it -- stopped with `TypeError: unsupported operand type(s) for /: 'NoneType' and 'str'`, a message that says nothing about setup.

**Now.** The default folders (collages to cut, cut singles, the pose queue, the collage archive) are looked up only when a command actually needs one (`cropper.default_dir`). On a set-up machine they are exactly the same folders as before. On a machine that is not set up, everything loads; giving the folders explicitly (`-i`, `-o`) works; and leaving one out stops with "MouseReach is not configured ... Run: mousereach-setup". Tests: `tests/test_cropper_imports_without_config.py`.
## a damaged config.json is refused, never read as "not set up"

**What was wrong.** When `~/.mousereach/config.json` held a JSON error (a missing comma after a
hand edit, say), every MouseReach program read it as an EMPTY file, without a word. Every path
was then unset, the tools said "MouseReach is not configured -- run mousereach-setup", the lab's
shared settings file could not be found (it is found from `nas_root`), so the hand-score check
was silently skipped, and a save from `mousereach-setup` or the Setup panel rewrote the file with
only the few settings setup manages -- every other setting in it lost.

**What happens now** (`config.read_settings_file`, `config._load_config`):

- A missing file, or an empty one, still means "nothing set up yet".
- A file that exists but cannot be read, is not valid JSON, or does not hold a `{ ... }` object
  stops the program with a message naming the file, the line and column of the error, and what
  to do (fix that spot in a text editor, or restore the file from a backup). A byte-order mark
  at the start (Notepad writes one) is accepted. A file saved in another encoding than UTF-8 (an
  accented letter saved as "ANSI") is refused the same way, naming the byte that cannot be read
  and saying to save the file again as UTF-8.
- A program that already read the file cleanly -- a running watcher whose file is being edited
  -- keeps using the settings as it last read them, and logs the problem once per change of the
  file, so a half-saved edit does not stop it.
- `mousereach-setup` prints `[FAIL]` with the same message and exits with code 1. The app
  (`mousereach`) prints `[FAIL]` with the message and opens only the Setup screen, which shows it
  in red; the Setup panel of an app that was already open shows it in red the same way. Neither
  writes anything over the damaged file. (Importing MouseReach no longer reads the file by
  itself -- `from mousereach import Paths` is looked up on first use -- so these two commands get
  the chance to say what is wrong; `mousereach.settings_file` holds the reader and the error.)
- Every other command (the watcher, the review tools, the batch commands) stops with a Python
  traceback whose LAST line is the same message: the file, the line and column, and what to do.

**For an operator.** If a MouseReach command stops with "The settings file ... is damaged: ...
at line N, column M", open that file in a text editor, go to that line, and fix it (most often a
missing comma or quote at the end of the line before). Then run the command again.

Tests: `tests/test_damaged_config_file_is_refused.py`.

## an unreadable lab settings file holds the hand-score check; it never switches it off

**What was wrong.** The hand-score settings (`hand_scores`: which scores file, which projects
need it) usually live only in the lab settings file on the storage drive,
`<nas_root>/mousereach_lab_config.json`. That file was read leniently: a file that did not parse
(one bad hand edit), or a storage drive that could not be reached for a moment, read exactly like
"no such setting". The check before triage then answered "no hand-scores file configured" and
every analysed video went on to the gate, kinematics and filing WITHOUT being compared with its
hand scores -- and filed means done. The filing rules (`filing`) are read from the same file, and
the same lenient read made every project fall back to a folder under its own code, which no lookup
that asks the rules ever searches.

**What happens now** (`config.load_lab_config(strict=True)`, `config.lab_setting(..., strict=True)`):

- The two settings that guard a check read the lab file strictly. "Not set" now means only: the
  shared pipeline folder can be seen and there is no lab file in it, or the file has no such
  section. A lab file that exists but cannot be read or parsed, or a shared pipeline folder that
  cannot be reached, is an error, never "not set". So is a lab file that exists but is EMPTY: the
  lab file is only ever written whole, by a person who put settings in it, so an empty one is a
  file caught in the middle of being saved by an editor, or blanked by accident -- read as "no
  settings", that moment switched the hand-score check off for the videos checked in it. (A
  person's own `config.json` that is empty still just means "not set up yet".)
- **Hand scores** (`hand_scores.settings`): that error makes the check one that could not run.
  The video is HELD where it is (in 'processing', in the local Processing folder, before triage,
  kinematics and filing), and listed in RED in `<nas_root>/attention/<host>_hand_scores.json`
  (`hand_score_check_failed`, `needs_person`), with the message naming the file and what is
  wrong. Nothing is recorded in its outcomes file as if it had been checked. Once the file is
  fixed, the watcher sees the change at its next cycle, checks the video again, and it goes on by
  itself. The attention list is written whenever a video is held, also while the settings cannot
  be read.
- **Filing rules** (`config.filing_rules`): the rules the process last read cleanly are kept, with
  a warning once per run; when it has none yet, the archive step stops with the message (as it
  does for a malformed rule) instead of filing into a fallback folder. The failure is logged once
  and remembered for a minute, like good rules: the file is not read again for every video in
  every cycle (on an unreachable share each read can hang for seconds).
- Every other lab-wide setting still reads leniently (a warning once per run; the setting is
  unset).

**For an operator.** If the Pipeline Dashboard or the attention list shows analysed videos held
in red because "the check against its hand scores could not run" and the reason names
`mousereach_lab_config.json`, open that file in a text editor and fix the spot the message names
(or reconnect the storage drive if it says the folder cannot be reached; if it says the file is
empty, restore it from a backup or write its settings back in). The held videos go on by
themselves; nothing else needs doing. A bad edit of that file therefore holds every analysed Pillar
video, of any project, on every processing machine until it is fixed -- which projects need the
comparison is itself in that file, so none can be let through. That is intended: none of them can
be compared until then. Once it is fixed, the held videos go on by themselves also in a lab that
has no `hand_scores` section at all (the watcher tells "settings unreadable" apart from "no
scores file set", `hand_scores.scores_pair_stamp`).

Tests: `tests/test_hand_scores_held_when_lab_file_unreadable.py`, `tests/test_filing_rules.py`.

## the hand-scores file and its manifest are read as a pair

**What was wrong.** The hand scores come as two files written by another tool: the scores CSV and,
beside it, a JSON manifest (`last_successful_import` per cohort, `sheets_seen`, `full_import_at`).
The writer replaces the CSV first and the manifest second -- two renames. The watcher cached the
pair keyed on the CSV alone, and checked a held video again only when the CSV changed. A read that
fell between the two renames therefore kept the OLD manifest beside the NEW scores until the next
import (normally a day later), and a video waiting for its cohort's import -- which is recorded in
the manifest -- was not looked at again when the manifest arrived.

**What happens now** (`hand_scores.load`, `hand_scores.scores_pair_stamp`):

- The cache is keyed on both files' size and modification time: a change to either is read.
- When the manifest has `scores_sha256` (the SHA-256 of the CSV it was written with) and the CSV
  read does not match it, both are read again up to 3 times, a second apart. If they still do not
  match, `ScoresPairMismatch` is raised and nothing is cached: the check could not run, the video
  is held and listed in red ("does not match the manifest beside it"), and it is checked again when
  either file changes. A manifest without `scores_sha256` (written before the key existed) is
  accepted as it is.
- A held video is picked again when the CSV OR the manifest changes (the stamp kept with each held
  video is both modification times). The `source_mtime` kept in a video's outcomes file is still the
  CSV's modification time.

**For an operator.** Nothing to do. If a red item says the hand-scores file "does not match the
manifest beside it" for more than a few minutes, run the sheet import again (it rewrites both
files); the held videos then go on by themselves.

Tests: `tests/test_hand_scores_file_pair.py`.

## a video whose hand scores cannot be found is held as a defect, never filed uncompared

**What was wrong.** In a project listed in `hand_scores.required_projects`, a video with no hand
scores was held until its cohort's sheet had been imported after the video was ready. If that
import still had no scores for the session, the watcher took it as "never scored by hand" and let
the video go on to the gate, kinematics and filing WITHOUT the comparison (its outcomes file kept
the verdict `never_scored`). But in such a project every session is scored by hand at the bench
before its videos enter the pipeline, so no scores after an import means the sheet's row is
absent or misnamed, or the import did not match it to the video -- which looked exactly the same
from the watcher. Such a video was filed uncompared, and nothing ever compared it later.

**What happens now** (`_hand_score_precheck`, `hand_scores.write_attention`):

- Until the cohort's sheet has been imported after the video entered 'processing', the video
  WAITS: held where it is, listed grey (`hand_scores_waiting`), one `hand_score_check` /
  `waiting` row in the processing log -- as before.
- After that import, still no scores: the scores are MISSING. The video STAYS held (in
  'processing', files in the local Processing folder, before triage, kinematics and filing). It is
  listed in red (`hand_scores_missing`, `needs_person`) with what to check, the processing log gets
  one `hand_score_check` / `missing` row, and the watcher log one warning. Nothing is written into
  its outcomes file. It is checked again whenever the scores file or its manifest changes, and goes
  on by itself -- compared like any other video -- once an import brings its scores.
- A cohort with no import at all and no sheet (or a name no sheet has): after the next import of
  every sheet, its videos are held as missing their scores the same way, but their red line, log
  row and warning say that NO TRACKING SHEET was found for the cohort (the attention item carries
  `"no_sheet": true`; `hand_scores.no_sheet_for_cohort`). WHY a separate message: "the <cohort>
  sheet was imported ... fix its row" would be false here and send the person looking for a sheet
  that does not exist, so the hold would never clear.
- The census counts these videos with the other hand-score holds.
- Projects not in `required_projects`, Easy and Flat trays, and a machine with no scores file
  configured are not checked, as before.

**For an operator.** A red line "... the <cohort> sheet was imported after the video was ready and
has no hand scores for this session" means: open that cohort's tracking sheet and find the
session (its date, the animal, the tray). If the row is missing, enter the scores; if it is there,
correct the row so its date, animal and tray match the video's exactly -- the sheet decides. Do
not rename the held video: it is being worked in the watcher's own Processing folder, nothing
renames a video there, and renamed files would belong to no video, so the hold would never clear.
After the next sheet import the video is compared and carries on; nothing else needs doing.

A red line "... no tracking sheet was found for cohort <cohort> ..." means the sheets folder has
no tracking sheet for that cohort at all. Add the cohort's sheet to the sheets folder, or, if a
sheet is there under a misspelled cohort, correct the cohort in its file name. If instead the
video's name carries the wrong cohort, do not rename the held files (same reason as above): tell
whoever maintains the pipeline. After the next sheet import the video is compared and carries on.

**Videos filed before this change** with the kept verdict `never_scored` (key `hand_scores`,
`verdict` `never_scored` in their outcomes file) were filed without the comparison. The processing
server's watcher now compares them by itself after every change of the hand-scores file, leaves
them filed and unchanged, and lists every disagreement, every video whose scores are still missing
after its cohort's import, and every comparison that could not run in the attention list
`<NAS root>/attention/<host>_filed_hand_scores.json` -- see "filed videos that were never compared with their hand scores are compared when the scores arrive".

Tests: `tests/test_missing_hand_scores_hold.py`, `tests/test_hand_score_check_before_triage.py`.

## a hand-score hold survives a watcher restart

**What was wrong.** The list of videos held for their hand scores (waiting for the sheet's import,
or missing their scores) lived only in the processing watcher's memory. At every start it was
emptied, so each held video -- still in 'processing', its files in place -- was picked again and
run through segmentation, reach detection, outcome detection and reach assignment in full, only to
be held again. A night of held videos cost hours of analysis after every restart.

**What happens now** (`ProcessingOrchestrator._restore_score_waits`, `_restored_hold_start`,
`resume_point.restored_hold_start`):

- At start the watcher reads its own attention list, `<NAS root>/attention/<host>_hand_scores.json`
  (it rewrites that file whenever a hold changes, so it is the record of what was held). Each
  item that is a wait (`hand_scores_waiting`) or missing scores (`hand_scores_missing`) is
  restored, but only when the video's row is still 'processing' with the same
  `processing_started_at` the hold was measured from. Anything else -- the video moved on, was
  reset, or its row was re-stamped -- is not restored and runs as a fresh pick. A check that could
  not run (`hand_score_check_failed`) is not restored: it is simply checked again in full.
- A restored video still does not count against `max_local_pending`, keeps its place in the list
  a person sees, and is picked once to be checked again.
- A restored video that had come back from a review queue (its row still carries `resume_stage`)
  resumes exactly as any review return does (`_resume_point`): the cuts and answers the person
  worked on are kept while they pass the declared-version test, and the steps after the one that
  sent it run again. The rule below is for every other restored hold.
- That run reuses an algorithm output only while it is ACCEPTABLE: it exists, was made from the pose
  this run uses and the pose model declared now, and carries a version at or above its step's
  number of its step (`pipeline.versions.version_acceptable`, the rule
  below). It is not compared with the declared or the running code's version: code newer than
  the declaration knows is accepted. The run starts at the first output that is not acceptable and runs every
  step after it; a person's cuts are exempt from the segmenter's version, as everywhere else. The
  processing log shows it as a `pipeline` / `resumed` row, for example "held for hand scores before
  a restart: its analysis is reused; the checks run again" or "... runs again from 'reach' --
  reach_detector output is version X, below what is accepted (8.1.0)".
- When the attention list cannot be read, nothing is restored and held videos are analysed again
  in full, as before (a warning in the watcher log says so).

**Not changed.** A graphics-card node that also analyses (`also_process`) still starts with an
empty list; its held videos run in full once after a restart, as before.

**For an operator.** Nothing to do. Restarting the processing watcher no longer re-analyses every
held video.

Tests: `tests/test_hand_score_hold_survives_restart.py`.

## routing into and out of the review queues is all-or-nothing and never deletes a person's file

Every route into a queue goes through `review_gate.route_to_queue` (which calls
`review_routing.move_video_bundle`), and every return out of one through
`review_return._return_to_processing`. The rules below are what those functions do; the
operator-level description is in `docs/REVIEW_TOOLS.md`, "Moving a video into or out of a
queue never deletes or overwrites a person's file".

- **Routing onto itself.** When the source folder IS the destination bundle (a video already in
  the queue it is sent to), `route_to_queue` moves nothing, rewrites neither the routing record
  nor the review manifest, and only records the queue's state in the watcher database.
  `move_video_bundle` returns at once in that case too, and `_safe_move` does nothing when source
  and destination are the same file. Before, each file was "moved" onto itself and the overwrite
  step deleted it. Tests: `tests/test_route_onto_itself_moves_nothing.py`.
- **Flag Session in the re-segmentation queue.** `CausalReviewWidget._flag_session` checks the
  folder the bundle is in (not the window's mode); when that is the deep-review queue it records
  the flag, sets aside any earlier clear and does not route. Test:
  `test_flag_session_in_the_resegmentation_queue_keeps_every_file`.
- **No merge into an existing folder.** When `<queue>/<video>` exists and the source is any
  other folder, `route_to_queue` calls `review_gate._clear_the_way` before anything moves: an
  empty folder is removed; the video's live bundle (`review_gate.queue_folder_is_live`: live when
  the row is held in THAT queue -- 'triage' for the triage queue, 'deep_review' for the
  deep-review queue -- or there is no database, or the folder holds a queue record or a person's
  file and the route is not a pipeline run whose `processing_started_at` is later than the
  folder's `routed_at` and newest file time, `folder_last_touched`) raises `AlreadyInQueueError`
  and is listed (`note_folder_in_the_way`, kind `queue_folder_in_the_way`); any other folder
  (records only, or not the live bundle, or a folder already holding the leftover note) is cleared
  as a leftover under the return claim, with the files the route brings as the live copy
  (`review_routing.clear_leftover`) -- when it is gone the route goes on, when something was kept
  the route raises `AlreadyInQueueError` (listed by the leftover's own item). The route command
  reports a held video as `held` before touching anything (`route_cli._held_in_a_queue`) and
  writes any requested flags into the held triage bundle's outcomes under the return claim
  (`route_cli._ask_in_held_bundle`; never into a folder holding the leftover note); a question it
  cannot record is `unrecorded` and fails the exit code. For a video it does route, it decides
  what to ask by reading only, takes the return claim, routes (all or nothing), and only then
  writes the flags into the BUNDLE's outcomes (`route_cli._record_question`), so a failed or
  refused route leaves the filed folder byte for byte as it was. The attention lists are written
  only when the review root lies inside the NAS root (`review_routing.attention_dir`). WHY the
  folder and not the row alone: rows of bundles escalated before the window recorded the move
  stayed 'triage' while the reviewer's bundle sat in deep review, and a row-only test would have
  cleared that bundle away. Tests: `tests/test_route_never_merges_into_a_held_bundle.py`,
  `tests/test_queue_folder_never_blocks_a_route.py`, `tests/test_live_bundle_judged_by_its_folder.py`.
- **Queue leftovers are deleted once a current copy exists, never set aside.**
  `review_routing.clear_leftover(folder, video, live, why, what_to_do)` is the one rule for every
  leftover queue folder: the old copy a route meets (`_clear_the_way`), a triage copy of a video in
  deep review (`_empty_triage_copy`, also reached from the return scan the first time it sees such
  a copy), a stale or superseded bundle and an empty folder (`review_return._retire_stale_bundle`,
  `live` = the deep-review twin, or `_live_copy_of`: this machine's processing folder, then the
  filed results), and a released quality hold (`_release_to_posed`, `live` = the posed folder).
  Deleted: queue records; a file `live` holds byte for byte; the review when the durable store holds
  it byte for byte (`review_held_by_store` only compares; nothing is written into the store --
  WHY: a leftover's answers were made on cuts that are being or have been redone (a re-cut voids
  the answers given before it on every pellet whose frames moved), and the store's copy is merged
  into what every reader sees, so a copy put there could bring back answers a later save had
  replaced; and replacing a different stored review could put an older answer where every reader
  looks); machine outputs when `live` is not empty. Kept where it is: anything
  else. A folder left with something kept gets the note `LEFT_FOR_A_PERSON.json` and an item
  (`left_for_a_person`) in this machine's `<NAS root>/attention/<host>_queue_folders_for_a_person.json`;
  the return scan skips a folder holding the note (triage loop: from the listing it already takes;
  deep loop: one existence check per bundle), `repair_unfinished_routes` skips it, and
  `refresh_for_a_person` drops the item once the folder or its note is gone (it looks only at
  listed folders). The list is changed only under its lock file (`causal_review_io._locked_update`;
  WHY: the watcher, a review window and the dashboard on one machine all write it). WHY at all:
  machine leftovers went to `_Problematic`, which is only for cases the pipeline cannot process at
  all, and a person's files went there unseen or were deleted. Tests:
  `tests/test_queue_folder_never_blocks_a_route.py`, `tests/test_person_files_are_kept_apart.py`,
  `tests/test_review_return_stale.py`, `tests/test_review_return_superseded.py`,
  `tests/test_release_lifted_qc_holds.py`, `tests/test_deep_review_keeps_triage_person_files.py`.
- **A leftover is never a hold.** `review_routing.is_queue_bundle(folder)` (a folder, not holding
  `LEFT_NOTE`) is the one test every reader of the queue folders uses for "the video is held here":
  `deep_review_stems`, `in_deep_review` and `superseded_by_deep_review` (so `route_to_queue` takes
  its triage-to-deep-review branch only when a LIVE deep-review bundle exists), `route_cli.
  _held_in_a_queue` and its held-bundle question, `DLCOrchestrator._already_done_or_held` (also what `_record_finished_child` records), `_retire_claim_after_hold`,
  `ProcessingOrchestrator._no_pose_for_reprocess`, `repose._held_in_triage_on_disk` (which still
  answers True when the share cannot be read), `review_gate._drop_triage_copy`, `census.runner.
  bundles_in` (also the consistency check's `reconcile`) and the dashboard's `folder_scan`. The
  return scan already skipped such folders. WHY: a later triage route of a video whose deep-review
  folder was only a leftover took "deep review supersedes triage", set the row to 'deep_review',
  moved nothing and returned the leftover; the run's files stayed in Processing and the video had no
  live bundle. Tests: `tests/test_leftover_is_not_a_hold.py`.
- **A person's results file is read, not judged by name.** `review_routing.is_person_file` reads
  `<video>_segments.json`, `_reaches.json` and `_pellet_outcomes.json` (`_REVIEWED_IN_PLACE`) and
  counts one as a person's when it holds `validation_status` 'validated', `boundary_source` 'human',
  or `human_verified` / `human_corrected` / `triage_cleared` true anywhere inside (top level, per
  segment, per reach), or a segment `review/clear_guard` counts as locked; an unreadable one counts as
  a person's. Other machine outputs (features, processing manifest, triage record, assignments) are
  judged by name: they are derived and made again. Every caller (`clear_leftover`,
  `_move_keeping_person_files`, `review_return._files_in_the_way`, `queue_folder_is_live`,
  `discard_run_outputs`) still deletes or replaces a byte-identical copy. WHY: the review tools save
  into the machine-named files (the segmentation review writes 'validated' with no
  `boundary_source`), so a name rule deleted or replaced a person's corrections. Tests:
  `tests/test_reviewed_results_are_a_persons_files.py`.
- **Leftovers are listed in the review tool.** `review_routing.leftover_folders()` lists every
  folder holding `LEFT_NOTE` directly in either queue, read from the folders (not from any machine's
  attention list); the Review Queues tab's "Folders left for a person" panel shows them, plus
  `queue_folder_in_the_way` items from the attention lists, in `dashboard/attention_dialog.py`'s
  window. `attention_actions.actions_for` gives `left_for_a_person` (and `queue_folder_in_the_way`
  over such a folder) one action, 'delete_leftover' -> `review_routing.delete_leftover_folder`: only
  a folder named for the video, directly in a configured queue, holding the note, under the video's
  return claim; the note is deleted last, so a delete that stops part-way leaves a folder still
  marked as a leftover. A `queue_folder_in_the_way` over a live bundle gets a `note:` line (finish
  its review). Tests: `tests/test_leftovers_are_listed_in_the_review_tool.py`.
- **The dashboard's Resolve window.** `route_unfinished` items have these actions
  (`watcher/attention_actions.py`, `actions_for` / `perform`, shown by `dashboard/attention_dialog.py`):
  'finish_now' (the watcher's `_finish_failed_moves`, with this computer's watcher record) and
  'accept_missing:<file>' (only when the file is in neither place; crosses it off under the bundle
  claim, keeping the whole entry under `resolved_by_a_person`). Two differing copies, or a file at
  the source of a video not held in the bundle's queue (`_source_not_held` ->
  `review_return._held_in_this_queue`), get a `note:` line instead of a button. WHY no other
  button: every earlier action set a copy aside or deleted one, and which copy is right is a
  person's call. Test: `tests/test_attention_items_are_resolved_in_the_gui.py`.
- **An unusable pose of a filed older-model video is sent for a new pose.**
  `BaseOrchestrator._pose_check_before_segmentation` runs `pipeline.pose_check.check_pose` before
  segmentation in both pipelines (the processing server's `_run_pipeline` and a GPU node's local
  pipeline). Unusable (does not load as a pose table, no frames, or lacks SABL/SABR, plus
  BOXL/BOXR on a segmented tray) -> `_pose_is_unusable(video_id, why, pose_path)`, which logs a
  `pose_check failed` step and then acts only in the one settled case,
  `_new_pose_requestable`: a filed video (row `db.last_filed_at` set and `repose.archived_video` found)
  whose unusable pose is from another model than the declared one (`repose.scorer_of(pose_path) !=
  repose.declared_scorer()`) is set `outdated` with `reprocess_scope='full'` and `mark_reason='pose
  unusable: ...'` (the existing re-pose round trip then publishes a request:
  `declared_pose_in_archive` finds no declared-model pose), the run stops, and the row is listed
  grey in `attention/<host>_waiting_for_pose.json` (`_write_pose_attention`, 'outdated' rows only);
  a later usable pose clears `mark_reason`. Every other case returns 'as_before' and the run goes on
  exactly as before the check existed. The quality triage's 'Could not read DLC file' and 'Missing
  SABL or SABR' flags carry category `pose_unusable` (`pose_check.POSE_UNUSABLE`);
  `_run_quality_triage` returns `review_gate.QC_POSE_UNUSABLE` for them only when
  `_new_pose_requestable` holds, and the verdict as before otherwise. A file that cannot be opened
  stays with `segmentation_could_not_run`. OPEN (not implemented): what to do with
  a filed video whose unusable pose is the declared model's own (the round trip matches a
  declared-model pose by file name only, so it would find the same file and never write a
  request), how a video that is not filed gets a new pose, and after how many unusable poses a
  video is listed red. Test: `tests/test_unusable_pose_is_never_sent_to_review.py`.
- **A refused route never fails the video.** In the watcher's pipeline (the processing server's
  `_gate_held` and segmentation-failed route, and the same two places of a GPU node that also
  processes), `AlreadyInQueueError` is caught: nothing has moved, the video stays 'processing' with
  its files in Processing, one line `review_gate refused` goes into its processing log, and the
  pipeline does not pick it again for 30 minutes (`ROUTE_REFUSED_WAIT_S`,
  `_note_route_refused` / `_route_refused_waiting`). WHY: a refusal is a passing state of the
  shared folders (a file held open in a review window, another program holding the claim), and
  `mark_failed` counted it towards the video's retry limit, so an open window could leave the video
  failed for good. The refusal is listed in the attention panel.
  The wait repeats every 30 minutes for as long as the cause lasts (a live bundle in the queue, or
  an old folder kept for a person: until a person has dealt with that folder). A refusal after the analysis (`_gate_held`, the local
  pipeline's gate, `_route_pellet_numbers_unknown`) is noted `analysed=True`
  (`_refused_after_analysis`), and the next run reuses the stage outputs in Processing exactly as
  a video held for its hand scores does (`_forget_route_refusal` returns True; both pipelines'
  resume test) -- no re-segmentation every half hour. The segmentation-failed route's refusal is
  not, so its next run segments again. The list is in memory: after a restart the video runs in
  full once (`tests/test_refused_route_reuses_the_analysis.py`).
  The route the hand-score check makes (pellet numbers in doubt -> manual segmentation,
  `_route_pellet_numbers_unknown`) is handled the same way: a refusal there is a refused route,
  not "the hand-score check could not run". A video waiting after a refused route does not count
  against `max_local_pending` (`_held_for_refused_route`), from the refusal until the pipeline
  next starts on it (`_forget_route_refusal`), exactly as videos held for their hand scores do not:
  it is analysed already and only waits for a queue folder, and a refusal can last a weekend (a
  window holding a file open) or until a person deals with a folder. Counted, two of them stopped all
  intake with the default limit of 2. Like the hand-score holds, the list lives only in the
  watcher's memory: after a restart each such video is run once more and, if still refused,
  listed again. Test: `tests/test_refused_route_does_not_fail_the_video.py`.
- **Hold recorded before the manifest.** `route_to_queue` sets the database state right after
  `move_video_bundle`, then writes the review manifest with the one-step writer
  (`fsutil.write_json_atomic`, retried on a passing hold); a failure there is logged, not raised.
  `review_return.repair_unfinished_routes` (called by every return scan, acting at most every
  `ROUTE_REPAIR_INTERVAL_S` = 10 minutes) writes a missing manifest again for any bundle in either
  queue that has a routing record and some file of the video, under the return claim, with the
  step that sent the video (`route_to_queue` keeps `held_at_step` in the routing record too), so
  the return still resumes just after that step. Whether a manifest is missing is read from the
  bundle's listing (the triage scan's own listing is reused); a routing record is opened only when
  its size or modified time changed since the last pass (`_record_flags`, `_record_flags_cache`).
  WHY: opening a record on the share costs several times a listing, and reading every record of a
  queue of thousands of bundles every ten minutes kept the watcher on the share for minutes.
  Tests: `tests/test_route_records_hold_before_manifest.py`,
  `tests/test_unfinished_routes_are_finished.py::test_a_routing_record_is_read_only_when_it_changed`.
- **Returns are all or nothing.** `_return_to_processing` plans every move (inputs first, the
  clear marker last), records each one done, and sets 'processing' (`_set_processing_state`) in
  the same try. Any failure puts every moved file back (`_undo_return_moves`, newest first; a
  partial copy at the destination of the move that failed is deleted when its source is still in
  the bundle and the move created it -- the destination was not there before, or is identical --
  so a file of another run already in Processing is never deleted), backs the bundle off for
  `RETURN_RETRY_S`, and returns False. The queue records are
  deleted only after the state is set. Before any move, `_files_in_the_way` checks every planned
  destination: a different same-named file in the processing folder that is a person's file or an
  input stops the return (nothing moves; backed off; listed as `return_blocked`, dropped when a
  return of that bundle goes through); an identical file or an older run's machine output is
  replaced. WHY: the move replaced it (a person's hand-set cuts were lost), and setting it aside in
  a hidden folder hid it from everyone. Tests: section (f) of `tests/test_review_return_safety.py`.
  A return stopped because the video file is held open (WinError 32) is listed the same way, saying
  a review window or another program has it, and `return_blocked` items are also rows of the Review
  Queues tab's "Folders left for a person" (no button: closing that window is the action). WHY: it
  was only logged, and the video waited unseen for as long as the window stayed open. Test:
  `tests/test_blocked_return_is_shown.py`.
  **One exception: the video itself, held open but readable.** When the move that fails is the
  video's own `<stem>.mp4`, the failure is a sharing violation (WinError 32), and the copy in the
  processing folder is proven complete -- the same size and the same bytes, compared in full
  (`_video_copy_stands`; it makes the copy itself when the move was a rename within one drive and
  left none) -- the return goes on with that copy: the other files move, the state is set, the
  queue records are dropped. The held file is not deleted and not waited for. Its folder stays in
  the queue and is marked as a leftover (`review_routing.clear_leftover` with no live copy named,
  so the machine deletes nothing there): it gets `LEFT_FOR_A_PERSON.json`, is listed under
  "Folders left for a person", and is passed over by the return scan, the gate, the review tools'
  lists and the counts, so the video is in one place and is never taken back a second time. A
  person deletes the folder from that list once the window is closed. If a later move or the state
  write fails, the kept copy is deleted with everything else put back. A video that cannot be
  read, a copy that is short or differs, and every other held file stop the return as before.
  WHY: a window that shows a video lets other programs read it but not move or delete it; a
  finished video waited for as long as such a window stayed open, days when it was left open in a
  session nobody was sitting at, while every byte the pipeline needs could be read. Tests:
  `tests/test_return_when_video_is_held_open.py`.
- **Person's files.** `review_routing.is_person_file` / `is_machine_output` / `is_input_file`
  classify a video's files: machine outputs are `archive.supersede._ALGO_SUFFIXES` plus the queue
  records; anything else not an input, and a `_segments.json` with `boundary_source` 'human' (or
  unreadable), is a person's. `move_video_bundle` (and its publish fallback) never replaces a
  person's file with a different one (`PersonFileInTheWay`, listed in `failed_files`).
  `review_return._retire_stale_bundle` clears a stale bundle as a leftover against the live copy
  the caller names (see "Queue leftovers" above). Tests:
  `tests/test_person_files_are_kept_apart.py`, `tests/test_queue_folder_never_blocks_a_route.py`.
- **Deep review beats triage without deleting a person's file.** `_drop_triage_copy` no longer
  removes the triage folder whole, and `discard_run_outputs` keeps a person's file where it is
  (listed) unless the deep-review bundle holds it byte for byte (see "deep review supersedes
  triage" above). No answer is carried into the deep-review bundle by `_empty_triage_copy`. WHY:
  its cuts are being redone; a review or ground truth moved into the deep-review bundle travelled
  back into Processing with it. The review's copy in the durable store is still read by the review
  readers, and once the video is re-cut -- by a person saving new cuts, or by the segmenter
  cutting again (a triage return whose algorithm cuts are out of date) -- an answer in it given
  before then follows its frames onto the same-presentation pellet; any other is kept in the file
  and its pellet is asked again (`index_review_by_segment`, keyed on
  `causal_review_io.cuts_set_at`: the segments file's `corrected_at`, or `segmenter_recut_at` on
  the segmenter's cuts; see REVIEW_TOOLS.md, "After a re-cut the answers follow their frames").
  Escalate and the mislabel divert still carry the triage bundle's review and ground truth into
  deep review, where the same rule applies once the cuts are saved. NOT COVERED: a segmenter run that finds no earlier segments file anywhere
  records nothing (it cannot tell a first cut from a re-cut), so answers found elsewhere for that
  video are still matched to its cuts by frame overlap. Tests: `tests/test_deep_review_keeps_triage_person_files.py`.
- **Queue folder check reads the dict entries.** `orchestrator.queue_folder_holds_this_run`
  reads each `failed_files` entry's `name` (entries are dicts with `name`, `error`, `source`; the
  oldest records hold bare names), so a route that could not move the run's processing manifest is
  recognised as holding this run. Before, the str() of the dict was taken for a file name and the
  check never matched. Tests: `tests/test_queue_folder_holds_this_run.py`.
- **Unfinished routes.** `move_video_bundle(..., all_or_nothing=True)` (passed through
  `route_to_queue` / `route_deep_review`) puts every moved file back and raises
  `RouteIncompleteError` when any file fails; `route_cli.route_video` and the reprocessor's
  mislabel divert use it, since their source is the filed folder. The pipeline's own routes out of
  Processing keep going and record each failed file with its `source`;
  `review_return.repair_unfinished_routes` (the same ten-minute pass as the manifest repair) moves
  each one in under the return claim when it is still at its recorded place and no newer than
  `routed_at` (+60 s), records it under `finished_later` -- the whole entry (its `error` and
  `source`) with `finished` (how), `finished_at` and `finished_on` -- and lists every bundle still missing a
  file in `<NAS root>/attention/<host>_unfinished_routes.json` (written only when the list
  changes, and only when there is something to list or an earlier list to empty). A move that
  fails leaves no copy at its destination (`review_routing._move_leaving_no_copy`: a file held
  open is copied and then not deleted by `shutil.move`; the copy is deleted when it is new there
  or identical). `_finish_failed_moves` handles a listed file that is in the bundle AND still at
  its source: identical -- the source copy is deleted and recorded under `finished_later`;
  different -- listed, nothing deleted. A listed file that is in the bundle and at none of its
  candidate places (the entry's `source`, `<source_dir>/<name>`, `.incoming/<video>/<name>`; a
  candidate that is the bundle's own file is skipped) is crossed off as finished too -- a person
  moved it in, as the attention panel asks. The record is rewritten with `os.utime` putting back
  its old modified time, because `_superseded_by_archive` judges a bundle by its files' times. Every
  write of a routing record replaces it in one step (`review_routing._write_routing_manifest` ->
  `fsutil.write_json_atomic`): a rewrite cut off part-way leaves the old record whole instead of a
  truncated one that reads as no record (`tests/test_routing_record_rewrite_is_atomic.py`). Every routing record names the machine that made it
  (`routed_by`); a source not under the NAS or review root is finished only by that machine
  (`_on_shared_storage`), and an entry of a record without `routed_by` whose local source file
  exists is listed, never acted on. With a watcher database (`scan_review_queues` passes its `db`
  to `repair_unfinished_routes`, and on to `_finish_failed_moves`), a file at a source is moved or
  deleted only while the row says the video is held in that bundle's queue
  (`_held_in_this_queue`); otherwise, or when the row is missing, the entry is listed for a person
  and nothing moves. WHY: intake and returns keep a file's modified time, so a re-run's mp4 at the
  source looks older than the route and the newer-than-the-route rule cannot protect it. Tests:
  `tests/test_unfinished_routes_are_finished.py` (the held-file tests hold a real open handle).



## failed and unresolvable videos -- state changes, resets, retries and re-drives

This section collects how a video that went wrong on one machine is changed, reset, retried
and taken up again. Each part says what a person sees and what to do.

**A state change is one step.** Every change of a video's state in the watcher database
(`update_state`, `force_state`, `mark_failed`, `mark_unresolvable`, `reset_failed`) reads the
row's current state and writes the new one while holding the database's write lock. Two separate statements would let another program writing the same database (a review window, route-to-queue, a command-line tool) change the row in between, and its change would be silently overwritten by a state that had been checked against the old one. So the second program waits for the first (or, after the wait limit, gets "database is locked",
which the watcher retries on a network drive) and is checked against the state the first one
wrote. A `force_state` WARNING line is written only after the change is saved. For an operator:
nothing to do. Where it lives: `watcher/db.py` `WatcherDB._state_write`; tests in
`tests/test_state_change_under_write_lock.py`.

**A person's reset (`mousereach-watch-reprocess`).** Three rules:
- With no `--from-step` the restart point is not guessed from the row alone (that would give 'discovered' for a row with no recorded pose and no validation time -- not a legal state after 'failed', so the reset would raise -- or 'validated', which on a GPU node means "waiting in the shared singles folder", where the file may not be). It is read from the files this machine holds, exactly as
  the automatic retries read them (`WatcherDB.infer_reset_state`): video and pose in the
  Processing folder -> `processing`; video in the DLC queue -> `dlc_complete` with a pose from
  the declared model beside it, else `dlc_queued`; a single whose copy into the DLC queue failed
  (error starting "could not copy it from the shared singles folder") and that is back at the
  top of the shared singles folder -> `validated` (that failure gave it back there, and its
  message tells a person to run this command). No files here: nothing changes and the
  `--from-step` choices are printed.
- A reset sets the failure count to 0, because keeping it would put the very next failure past `watcher.max_retries` and the automatic retries would never apply again; the old count and error are written to the processing log (step `reset`).
- It changes only a 'failed' row (the UPDATE itself requires
  'failed'), says "<video> not changed: it is '<state>', not failed." with what to do instead,
  and exits with code 1. `--all-failed` prints how many were really reset ("Reset K of N").
  The word after `--from-step` is no longer mistaken for the video id.
Where it lives: `watcher/db.py` `reset_failed`, `infer_reset_state`; `watcher/cli.py`
`main_reprocess`; tests in `tests/test_reset_failed_video.py`.

**`mousereach-watch-process-animal` never leaves a claim behind.** It queues a single only when
the video has no row on this machine or its row is `validated`, `failed` or `unresolvable` --
the states that can go to `dlc_queued`. Every other state is skipped ("SKIP <video> (already
<state>)") BEFORE anything is claimed. A fixed list of skipped states that missed `triage`, `deep_review`, `outdated`, `archiving` and `quarantined` would claim the shared file for those, then the move to `dlc_queued` would raise, and the command would stop mid-list (or leave its copy in the DLC queue) with the video in this machine's claim folder. A video a node already holds in its
claim folder is skipped too ("a copy is being posed by <node>; this one is a second copy").
Whatever fails after the claim -- the copy or the state change -- gives the claim back to the
shared folder and removes the DLC-queue copy this run made. For an operator: a claim left on a held video sits in `Single_Animal/.inflight/<this machine>/`; move that file
back to the top of `Single_Animal` by hand. Where it lives: `watcher/cli.py`
`main_process_animal`; tests in `tests/test_process_animal_states.py`.

**`mousereach-watch-unresolvable --retry` takes back only this node's own copy.** It does not search every folder (the posed folder and the filed folder included) and force `dlc_queued` on whatever it finds, on any machine: on the processing server no work step selects `dlc_queued`, so such a row would be stranded; on a GPU node a posed or filed copy is refused by the pose step and parked again. Instead:
- on a processing server it changes nothing and says that its watcher takes a video back by
  itself (the posed-folder scan) once the video and its pose are in Processing/Posed;
- on a GPU node only `DLC_Queue/<video>.mp4` is queued (`dlc_queued`); a copy at the top of the
  shared singles folder keeps the row `unresolvable` with the shared-folder reason, so the
  singles intake claims it properly (a row already waiting for the intake, or recorded as a
  second copy of a video another node holds, keeps its reason); any other copy is listed and
  left alone.
For an operator: on the processing server, rows put in `dlc_queued` by the old `--retry` are not
picked up by anything. `mousereach-watch-status` lists them under dlc_queued; a person checks
each one (where are its video and pose?) before anything is changed. Where it lives: `watcher/cli.py` `_retry_unresolvable`; tests in
`tests/test_unresolvable_retry.py`.

**Two kinds of 'unresolvable' row come back by themselves.**
- *Processing server, intake found the posed files incomplete.* A GPU node hands a video and its
  pose over one file at a time, so the server's intake can look while the set is still incomplete.
  The row is parked `unresolvable` with the reason "posed files not all in the posed folder when
  intake looked (...)" (`db.INTAKE_MISS_REASON`) and the server lets go of its posed claim at once.
  The posed-folder scan (`state.discover_dlc_staged`) does not leave such a row to come back only through the re-pose adoption (as a re-run of a filed video, in the lowest-priority bucket): it sets exactly such a row back to `dlc_complete` (ready for
  intake) as soon as the video and its pose are both in the posed folder; the re-pose adoption
  leaves it alone. Any other 'unresolvable' reason is not taken in by this scan.
- *GPU node, startup recovery: another node had the video before its pose finished.* The shared
  record says another node has the video at `discovered`, `validated`, `dlc_queued` or
  `dlc_running`, and this node has no file. The reason now starts "no file on this node; another
  node had it before its pose" (`single_claim.ELSEWHERE_BEFORE_POSE_REASON`), one of the reasons
  the singles intake re-drives: if that node gives the video back to the top of the shared singles
  folder, and no node holds a claim on it, the intake sets the row back to `validated` and any node
  may take it -- without waiting for this node's next restart. When the other node is past the
  pose (or the video is filed) the reason stays "no file on this node; <node> has it at state
  '<state>'", which is never re-driven.
For an operator: nothing to do. Rows parked before this change with the old wording come back
only at a restart, as before. Where it lives: `watcher/db.py` `INTAKE_MISS_REASON`;
`watcher/state.py` `discover_dlc_staged`; `watcher/repose.py` `adopt_staged_reposes`;
`watcher/coordination.py` `_elsewhere_reason`; `watcher/single_claim.py` `REDRIVE_REASONS`;
`ProcessingOrchestrator._intake_from_staging`. Tests in `tests/test_unresolvable_rows_come_back.py`.

**A GPU node retries a single whose copy into its DLC queue failed.** When the copy of a claimed
single into the node's DLC queue fails (a full disk, a dropped share), the video goes back to the
shared singles folder and the row becomes `failed` with a reason starting "could not copy it from
the shared singles folder into the DLC queue" (`single_claim.COPY_FAILED_REASON`). A GPU node's
work loop has no job list for failed rows, and the singles intake skipped every video it knew, so
this node never took it again -- with a single GPU node, nothing did. Now the singles intake sets
such a row back to `validated` (ready to be taken) once an hour has passed since the failure, while
its failure count is below `watcher.max_retries`, the file is back at the top of the folder and
stable, and no node holds a claim on it. The failure still counts; after the last retry the row
stays `failed` for a person (`mousereach-watch-reprocess <video>` once the cause is fixed). WHY the
hour and the limit: without them a node with a full disk would copy a whole video every couple of
minutes. Only this reason is retried this way: a failed pose or hand-off is not. Where it lives:
`watcher/state.py` `_copy_failed_retry_due`, `discover_new_singles`;
`DLCOrchestrator._adopt_single_for_dlc`. Tests in `tests/test_copy_failed_single_retried.py`.

**The hand-off to the posed folder moves only files this GPU node holds.** The stage step
(`_stage_to_nas`) finds a `dlc_complete` video by name and MOVES every file of it that it finds
into Processing/Posed. Its search also covered the top of the shared singles folder, and a path
recorded on the row inside the filed folder was used even with the archive search switched off.
So a row with no local copy (after cross-node recovery, or after a node gave the video back) moved
a shared, unposed video into Posed and deleted it from the singles folder; a row recording a filed
path would have moved a filed video's results. Now:
- the stage step hands on only a copy in this node's DLC queue or its own claim folder (the pose
  step's rule). Otherwise nothing is moved and the row becomes `unresolvable`, with the reason
  naming where the copy was; an unclaimed copy at the top of the shared folder gets the
  shared-folder reason, so the singles intake claims it properly;
- `locate_video_file` / `locate_pose_file` with the archive search off ignore a recorded path
  inside the filed folder, as they already ignored one inside Posed with the staging search off;
- startup recovery does not count a file at the top of the shared singles folder as "on this
  node" (it is waiting for any node to claim it);
- `mousereach-watch-unresolvable --sweep` on a GPU node looks only in this node's own folders: a
  copy in the filed folder, in Posed, at the top of the shared folder or in another node's claim
  folder is not recorded against a working state; such a row is swept to `unresolvable`. On a
  processing server (the role is read from the machine's watcher settings) the sweep still counts
  a copy in Posed -- where the server works a posed video from -- and, for a row in `outdated` or
  `archiving` only, the video's filed copy, so those rows get their path filled in as before.
For an operator: nothing to do. Where it lives: `watcher/locate.py` (`is_in_archive`);
`DLCOrchestrator._stage_to_nas`; `watcher/coordination.py` `_file_on_this_node`; `watcher/cli.py`
`main_unresolvable`. Tests in `tests/test_hand_off_moves_only_own_files.py`.

**A GPU node works its DLC-queue copy only while it holds the video.** The rule is "a node either
holds the claim or holds no copy it works". A node gives a claim back when its pose fails, when a
hand-off fails (the claim is no longer kept alive) or when it pauses; when the give-back could not
confirm the shared copy, the node kept its local DLC-queue copy -- and at its next start (or when a
person queued the row by hand) it posed that copy again while another node posed the shared one.
Now, at the start of every pose and when the watcher starts (`_recover_local_dlc_queue`, for rows
that are `unresolvable`, or `failed` with retries left), a DLC-queue copy is NOT worked when this node holds no claim
on the video (`Single_Animal/.inflight/<this node>/`), no re-pose was requested for it, and the
video is also:
- at the top of the shared singles folder -- the row stays `unresolvable` with the shared-folder
  reason, and the singles intake claims it properly (on this node or another);
- in another node's claim folder -- `unresolvable`, naming that node;
- already in the posed folder, the video AND a pose of it -- `unresolvable`, naming the posed copy.
  A video there without a pose is a hand-off that stopped half way (the video is copied first);
  the node finishes the hand-off from its own copies instead (`failed` with retries left ->
  `dlc_complete` when its pose is beside the queue copy).
A `failed` row that has used all its retries (`error_count` has reached `watcher.max_retries`) is
not looked at by the restart at all: it stays `failed` for a person (`mousereach-watch-reprocess`),
and the log says "failed with no retries left ... the row stays 'failed'". WHY: re-labelling it
`unresolvable` took it off the failed list, the singles intake then set it back to `validated`, and
the video was posed again once per restart with no limit.
A video in none of those places (one this node cut and could not publish, or one dropped straight
into its DLC queue) is worked as before, and so is a video this node holds the claim on. The
processing log shows step `dlc`, status `skipped` with the reason. A DLC-queue copy that is not
worked for one of these reasons is a machine leftover: the node DELETES `DLC_Queue/<video>.mp4` once
the copy it found elsewhere is confirmed to be the same size (the log says "deleted its DLC_Queue
copy ...; the current copy is ..."). If the sizes differ, or the other copy cannot be read, the
queue copy stays where it is -- it may be the only good copy -- and is not worked; nothing is ever
moved to a side folder. For an operator: nothing to do.
Known leftover (not closed here): a failed pose or hand-off is still retried only at a restart on
the node that failed it, and the CPU-pool fix below covers its own hand-off only.
Where it lives: `DLCOrchestrator._queue_copy_elsewhere`, `_drop_superseded_queue_copy`, `_process_single_dlc`,
`_recover_local_dlc_queue`. Tests in `tests/test_queue_copy_needs_the_claim.py`.

**The processing server asks the shared drive before taking in a posed video it has no row for.**
A video's posed copy stays in Processing/Posed while the video is analysed, held in a review queue
or failed; it is removed only once the video is filed. A server whose database has no row for such a
video (a rebuilt or replaced database, a row never written) would register the posed copy as new work, analyse the video again and route it into the queue folder that already held it. The posed-folder scan (`state.discover_dlc_staged`) therefore asks the same question a GPU node asks before
every pose (`locate.held_or_filed_on_share`):
- the video's bundle is in the triage or deep-review queue (or being routed into one, `.incoming`):
  the row is recorded in that queue's state and nothing is taken in. The queue folder must hold
  bundle files (any file apart from dot-files and file-manager leftovers such as `desktop.ini`); an
  EMPTY folder is residue, not a hold, and the video is taken in as usual. WHY: counted as a hold,
  an empty folder made the row 'triage' or 'deep_review'; the review return scan then removed the
  empty folder, and the row stayed held for good with nothing in any review tool. This NARROWS the
  hold rule everywhere it is used -- before, a queue folder counted as a hold as soon as it existed.
  A folder kept for a person (one holding the left-over note) is not a hold either, as in every
  other reader of the review queues (`review_routing.is_queue_bundle`).
  The same rule applies to a GPU node's check before a pose (`DLCOrchestrator._already_done_or_held`): an empty queue folder does not stop a pose. Only files directly in the queue folder count: real bundles are flat files
  (the review routing writes them that way), so a folder holding only sub-folders or dot-files is
  not a bundle;
- the video is filed and the posed pose is the one it was filed with (same DLC scorer as the filed
  manifest): the row is recorded `archived` and nothing is taken in;
- the video is filed but the posed pose is a different one: new pose information, taken in as
  before.
The processing log shows step `intake`, status `skipped`, with the reason. For an operator: nothing
to do.
The intake of a video that already HAS a row asks the review queues too (`ProcessingOrchestrator._held_in_review_queue_instead`, called first in `_intake_from_staging`).
A row reaches `dlc_complete` (waiting for intake) by a person's `mousereach-watch-reprocess
--from-step dlc_complete`, by the posed-folder scan bringing back an intake that had found its
files incomplete, or by a lifted quality hold. If the video's bundle is in the triage or
deep-review queue (or being routed into one), the row is recorded in that queue's state, nothing is
copied in, and the processing log shows step `intake`, status `skipped`, with the reason. Before,
such a video was analyzed again and routed at the queue folder that held a person's bundle. A
folder kept for a person (it holds the left-over note) is not a hold, so the leftover of a lifted
quality hold does not send the video back to its queue. "Already filed" is NOT asked for a video
that has a row: every way such a row gets to `dlc_complete` is a request for a fresh run (a lifted
hold of a re-run, a person's reset) or the rest of a first intake the posed-folder scan already
asked about, and a filed video's ordinary re-run goes through `outdated`, never through intake --
recording it `archived` would drop the run that was asked for. For an operator: nothing to do.
Tests: `tests/test_intake_asks_review_queues_for_known_rows.py`.
Known leftovers (not closed here): a failed video a person resets to `processing` (its files are
already in this machine's Processing folder) does not pass intake and is not asked; and a held,
failed or being-analyzed video's posed copy still stays in Processing/Posed, so that folder does
not yet hold only waiting work -- whether that copy is removed once the review bundle is published
with the same video and pose, or kept somewhere that is not a waiting-work location, is a decision
still to be made. Where it
lives: `watcher/locate.py` `held_or_filed_on_share` (moved there from
`DLCOrchestrator._already_done_or_held`, which now calls it); `watcher/state.py`
`_held_or_filed_instead`. Tests in `tests/test_posed_scan_asks_held_or_filed.py`.

## a collage that cannot be cropped, and a crop claim that is stuck, are listed for a person

What this means for an operator: a GPU node that cannot crop a collage now says so where a person
looks (the Pipeline Dashboard's red "Needs your attention" panel), instead of only in its log.
Each part below says what you see and what to do.

**An error before the crop starts.** If something fails while a node is still checking a collage
(its shared claim, or whether its children already exist) the collage has not started cropping, so
it cannot be recorded `failed` -- the database only lets a collage that was cropping fail. That refused write does not escape into the watcher's main loop, where the same collage would be picked again on the very next pass: (`DLCOrchestrator._fail_collage_after_dispatch_error`) the collage is left
as it was (`stable`), the error is logged at ERROR with the collage's name, and the collage is not
picked again for 30 minutes (`_CLAIM_RECHECK_S`), so a passing error is retried and a lasting one
does not spin the loop. A collage that was already cropping is recorded `failed` with the error,
exactly as before. Nothing to do; if the same ERROR comes back every 30 minutes, its message names
the cause. The wait is in memory: a watcher restart tries the collage again straight away.
Tests: `tests/test_collage_crop_failures_are_visible.py`.

**A collage that has used up its retries.** A collage whose crop failed is tried again while its
file is still in the intake folder (Unanalyzed\Multi-Animal), up to `watcher.max_retries` (3) times.
After that it is parked, and a parked collage is not left silent (a DEBUG line that nobody reads would leave its sessions uncut for good):
- the watcher log says it once per watcher run at WARNING, with the last error (`state.py`
  `discover_new_collages`, which records every such collage in `parked_collages` on each scan);
- every scan, the GPU node lists it in `<NAS root>/attention/<host>_collages.json`
  (`DLCOrchestrator._list_parked_collages`), so it appears in the Pipeline Dashboard's red "Needs
  your attention" panel with its name and last error. The item's kind is `collage_crop_parked`; it
  names the recording in `collage` and has no cohort (`cohort_id` empty), because a collage holds
  several animals and must not be filed under one animal's cohort;
- before listing, the node asks the shared claim: if another node has already cropped the collage,
  the row here is set `cropped` (the processing log names the node) and nothing is listed; if
  another node is cropping it right now (a claim younger than 24 hours), it is left to that node;
- the dashboard's health line now also names every collage this machine could not crop, with how
  often it was retried and the last error (`watcher/health.py`).

What to do when one is listed: read its error. Fix the cause, then on the machine named in the list
(the file name starts with it) open Watcher Control and press "Retry a collage..." (under "Live
pipeline status"), pick the collage from the list (each line shows how often it was retried and
its last error) and press OK -- or run `mousereach-watch-reprocess --collage <file name>` there.
Only that collage gets its retries back (its retry count goes to 0; the old count and the error
are kept in the processing log, step `retry`); the watcher's next scan tries it again while its
file is in the intake folder, with no restart, and no other collage or video on the machine is
touched (`WatcherDB.retry_parked_collage`; raising `max_retries` for the whole machine and restarting would give every failed video there another try too). Tests: `tests/test_retry_one_parked_collage.py`. When the collage crops, it drops off the
list at the next scan; it also drops off if its file is taken out of the intake folder. The list
file is rewritten only when it changes, and a list that cannot be written is a WARNING in the log,
never a stop of the scan.

**A crop claim that waits for its holder for ever.** A GPU node takes over another node's crop
claim once it has stayed unfinished ("cropping") for more than 24 hours -- except when videos cut
from that collage are already on record, because a second crop would pose them twice (see "Stale claims" above). Such a collage then waits for the node that holds the
claim, and if that node never runs again it is never finished; the only trace would be a log WARNING on each node that asked, so every GPU node that meets such a claim lists it in
`<NAS root>/attention/<host>_collage_claims.json` (`DLCOrchestrator._list_stuck_collage_claims`;
kind `collage_claim_stuck`, with `holder` and `claimed_at`, no cohort), and the dashboard's red
panel shows it -- once, even when several nodes list it (`attention.without_repeats`). It leaves the
list when the claim is finished, given back or taken over, when the claim is younger than 24 hours
again, or when the collage is no longer waiting on this node (cropped or failed here); the list is
emptied at each watcher's first scan and rebuilt as claims are asked about (each collage is asked
about at most every 30 minutes).

What to do when one is listed: start the watcher on the machine named as the holder. At its start
it crops the collage again, records it as cropped (see the next paragraph), or lists it as a
collage it could not crop. If that machine will never run again, a person has to decide what is
left to crop: no button releases a claim yet.

**A "cropped" mark lost at a restart.** When a node finishes cropping a collage it marks its shared
claim "cropped"; if that write fails it is resent until it lands (rule 6 above).
The list of marks still to send is only in memory, so a watcher stopped or crashed before the mark landed would forget it, and the shared claim would stay "cropping" under that node's name -- after a day
another node could take it over and crop the collage again, or, with its videos on record, it would wait for ever. The node therefore rebuilds (`DLCOrchestrator._seed_unsynced_collage_claims`) that list from the
records themselves: every shared claim that is this node's and still "cropping" while the collage is
"cropped" (or later) here. It does this at startup, after every reconnect to the shared database,
and before the first resend; the resend (`_retry_unsynced_collage_claims`) now runs on every scan,
not only when a collage is about to be picked. The log says so at WARNING (`were cropped here but
their shared claim still says 'cropping' ... sending 'cropped' again`). Nothing to do.

**A cut video that reached neither the share nor the node's queue.** After cutting a collage, a GPU
node puts each single-animal video in two places: the shared drive (already claimed by this node, so
another node can take it over) and its own DLC queue. If BOTH failed for one video -- the share could
not be written and the local copy failed -- the working file was the
only copy left, yet it was deleted with the working folder while the collage was recorded "cropped"
here and on the shared claim, so no node ever cut that video again. Now
(`DLCOrchestrator._process_collage`) such a video counts as a slot that could not be cut: the
collage is recorded "failed" with an error naming the video (`... was cut, but copied neither to the
shared drive nor into this node's DLC queue`), it is retried like any failed collage (above), the
retry takes the kept file into the queue (a child left 'validated' with its working file kept is first
offered to the single-adopt path) or cuts it again, and its working file is kept until a later attempt has placed a copy.
The videos that were placed stay queued. A video that reached the shared drive but not the queue is
not a failure: the shared copy is claimed by this node and is taken from there.
On a node with NO DLC queue configured the video is instead marked unresolvable with the reason 'no local DLC
queue is configured on this node' and its file is kept; the collage can still finish 'cropped' in that case. If the retries run
out, the collage is listed in the red panel as described above.

## a claim marker is never left empty

Claim markers (`Processing/Posed/.claims/`, `Review/.return_claims/`, made by
`watcher/claim_marker.py`) are written whole, never created empty and filled in afterwards. (An empty marker, left by a machine that stopped between those two steps -- a crash, a kill, a network drive that dropped -- reads as "claimed by an unknown machine", so even the machine that made it is refused the claim and cannot release it, and nobody can touch that video until the marker is three hours old and the sweep breaks it.) The marker's text is written first, to a temporary file beside it
(`<marker>.<machine>.<process>.<random>.tmp`), and the finished file is put in place under the
marker's name in one step that refuses to replace a marker already there (a rename on Windows, a
hard link elsewhere). So a marker is either there and names its holder, or is not there at all,
and the racing rule is unchanged: exactly one machine's marker appears. A machine that cannot
write the marker (the drive is unreachable) simply does not get the claim and tries again later;
the temporary file is removed. On a file system with no hard links (not Windows) the old
create-then-write is used, so a claim is still possible there.
For an operator: nothing to do. A leftover `*.tmp` file in a claims folder is harmless (nothing
reads it as a claim) and may be deleted. Where it lives: `claim_marker._create`. Tests in
`tests/test_claim_marker.py`.

## one watcher per machine, its configured role only, and a left-behind stop flag refuses a start

Three ways a machine could end up running the wrong watcher, or silently none:

- **A second watcher from the Watcher Control panel.** The command-line watcher took a
  machine-wide lock (a Windows named mutex) so that a second one exits; the panel's Start and Run
  Once buttons did not. They looked for another watcher only by reading running programs' command
  lines, which may not show a watcher of another Windows login. Now every start -- command line,
  scheduled task, Start, Run Once -- takes the SAME lock (`watcher/singleton.py`), and a start that
  finds it taken refuses ("A watcher is already running on this PC"). The panel keeps the lock while
  its watcher runs and gives it back when that watcher ends; a process that ends in any other way
  (a crash, a forced kill) loses it automatically. A lock created by another Windows login may be
  refused to this one with "access denied"; that also counts as taken. Where there is no such lock
  (not Windows) a start goes on, as before, and the log says the check is not available.
- **A watcher of the other role from the panel.** Start and Run Once used whatever the "Run as"
  drop-down showed instead of the machine's configured role, so a GPU-node watcher could run on a
  processing machine's database (or the reverse) and treat that machine's videos as work of its
  own. Now a "Run as" that differs from `mode` in the machine's settings is refused with a message
  saying how to change the role on purpose (change mode in the settings, Save, start again).
  Save also moves "Run as" to the saved mode, so that start is not refused a second time.
- **A stop flag left behind.** `watcher_stop.flag` (nothing reads a `cpu_pose_stop.flag`)
  makes a running watcher finish its current item and exit. A flag forgotten after a stop or an
  update made every later start exit on its first turn with one INFO line and exit code 0 -- a
  scheduled task reported success while the machine did nothing. Now a start that finds the flag
  refuses: a WARNING (and, on the command line, a line on the error output) naming the file and how
  long ago it was left, exit code 3 for `mousereach-watch`, a message box
  in the panel, and, while no watcher runs, a line in the Dashboard's health report. The flag is
  NEVER deleted by a start: the update procedure relies on it keeping a stopped machine stopped
  until the person updating removes it. A flag created while a watcher runs still stops it
  normally, with exit code 0. The Dashboard's Restart button, which a person presses on purpose,
  still clears the flag before it starts a watcher, as before.
For an operator: if a watcher will not start, read the message; USER_GUIDE.md "The watcher will not
start" says what to do for each. Where it lives: `watcher/singleton.py`,
`cli.main_watch`, `WatcherControlWidget._take_start_guards`, `CpuPosePool.run`,
`health.health_report`. Tests in `tests/test_start_guards.py`.

## the status command and the dashboard health line name the stuck videos

`mousereach-watch-status` printed only counts by state. Three kinds of stuck video were not on
it: an analysed video whose filing failed (it stays `processed` while the watcher waits out a
back-off kept only in its memory, so it looked like one about to be filed), a failed video's
reason (in its row, never printed), and the holds the watchers list for a person in
`<NAS root>/attention/`. Now, under the counts, the command lists: the videos held after a failed
filing attempt (found from the log: a `processed` row whose newest log row, by id, is a failed
`archive` step -- `WatcherDB.get_videos_held_by_failed_archive`), the failed videos with their
error, and every attention item with its list file and that list's age (a list of a watcher that
has stopped is not rewritten, so its age says how current it is). Each part is read on its own;
one that cannot be read prints a `[!]` line and the rest still shows. `--json` carries them under
`held_and_failed`. The Pipeline Dashboard's health line also names the videos held after a failed
filing. Tests: `tests/test_status_shows_held_and_failed.py`.

## only the watcher creates its database; other tools refuse a missing one

Opening the watcher database on a path where it does not exist CREATES an empty one there. A
tool pointed at the wrong file -- the default `<processing_root>/watcher.db` on a node whose
watcher writes a configured `watcher.db_path`, or a machine whose watcher has never run -- then
worked silently on that empty decoy. Now only a run of the watcher's own program creates the
database: `mousereach-watch`, the Watcher Control panel's Start / Run Once, "Run the pipeline
now", and -- under the conditions in "no watcher database yet: settled before anything runs, and
every refusal says what to press" below -- "Run chosen videos...". Everything else opens the
database the watcher really writes (`db_location.resolve_watcher_db_path`: the configured
`db_path` first) and refuses when it is missing:

- `mousereach-watch-process-animal` checks before its y/N question; nothing is copied or queued.
- `mousereach-uncrystallize` refuses (exit 1) instead of unlocking nothing in a new file.
- `mousereach-repose-videos` refuses (exit 2) before any bundle moves.
- The archive command's filing record (`archive.core.record_archived`) logs a WARNING that the
  filing was not recorded and returns False.
- The Pipeline Dashboard's database buttons (Re-run video, the health line, Publication Lock,
  Reprocess outdated, Import archive) and its video list use the live database and show
  "no watcher database at <path> -- " followed by the remedy for that reason when it
  is missing. **Reprocess outdated** in particular used the default path, so on a node with a
  `db_path` override it marked videos out of date in the decoy, where the watcher never looked.

What a person does when a tool says the database is missing: the message itself now says, by
reason (next-but-one section). For a file that has simply not been made yet: press **Run the
pipeline now** on the Run Pipeline tab once (or run `mousereach-watch --once`) -- no automatic
watcher has to be started; if a watcher is already
running there, check `watcher.db_path` in `~/.mousereach/config.json` (`mousereach-watch-status`
prints the file it uses on its first line, `[watcher db] <path>`). A decoy `watcher.db` left
beside a configured `db_path` is not read by anything: see the next update for the login whose
settings name no database. Tests: `tests/test_tools_never_create_a_decoy_watcher_db.py`,
`tests/test_archive_gate.py`.

## a login that cannot name the watcher database refuses; nothing falls back to the default file

Every Windows login on a machine has its own `~/.mousereach/config.json`, but all of them share
the processing folder. The resolver does not hand any login whose settings cannot be read, or whose settings have no `watcher.db_path`, the file `<processing_root>/watcher.db`. On a processing
server whose watcher writes a configured `db_path`, that file is a decoy -- so a second login
(a reviewer's, set up from a profile without `db_path`) would run `mousereach-crystallize`,
`mousereach-uncrystallize`, `mousereach-watch-process-animal`, `mousereach-repose-videos` or the
dashboard's Reprocess outdated against the decoy without a word: a publication lock or an
"outdated" mark the watcher never saw.

`db_location.resolve_watcher_db_path` follows these rules, in order:

1. the settings file cannot be read, or this login has no settings file at all -> refused
   (`WatcherDbUnnamed`), naming the file and the problem. A login with no settings file gets its
   processing folder from the machine-wide `MouseReach_PROCESSING_ROOT` variable and nothing
   about which database the watcher uses, so the default file under that folder would be a
   guess;
2. `watcher.db_path` is set -> that file;
2b. `db_path` is not set, but the lab profile for THIS machine -- the profile in
   lab_profiles.json whose `match.hostname` is this computer's name -- names
   `defaults.watcher.db_path` -> that file, with a log warning naming the profile and file. The
   profiles file is looked for where `mousereach-setup` looks, then as `lab_profiles.json` in the
   login's `nas_root`. WHY: a second reviewer's login on the server had no `db_path`, so its review
   window could not record a queue move; the machine profile is the lab's own record of this
   machine, not a guess. A profile matched only by drive letters is not used. No login's settings
   file is edited;
3. `watcher.mode` is `processing_server` and `db_path` is not set (nor by 2b) -> refused (`WatcherDbUnnamed`):
   the processing server's database must be named in the settings of every login that works
   with it;
4. otherwise -> `<processing_root>/watcher.db`, as before. This is the GPU PC's own default,
   and it is also what a login gets whose settings carry NO `watcher.mode`: the mode then
   defaults to `dlc_pc`, so rule 3 does not apply and there is no refusal. The refusal keys on
   `watcher.mode` = `processing_server`. On the processing server, therefore, every login's
   settings must carry `watcher.mode` `processing_server` AS WELL AS `watcher.db_path`; a login
   with a settings file but no mode still reads and writes `<processing_root>/watcher.db`
   silently (a known leftover: refusing a mode-less login would also stop a GPU PC whose
   settings never named a mode, which needs a decision first).

Everything uses this one resolver: every watcher command, the watcher itself (`mousereach-watch`
and the Watcher Control panel's Start / Run Once, which carry no copy of the fallback), the dashboard's database buttons, the review tools' Escalate / Flag Session, the
archive command, `mousereach-migrate-archive`'s row update (which does not try the default file first) and the manifest backfill. Commands print `ERROR: ...` and exit non-zero; the panels show
the reason (their status line reads `db: NOT NAMED -- <reason>`).

Two callers treated "no watcher database" as "a machine that does not run the watcher" and went
on with the files alone: the archive command's filing check and the dashboard's attention-item
buttons. They now ask `db_location.watcher_db_unnamed_reason()` first, and a login that cannot
name its database is refused ("cannot tell which database" is not "no database"). A machine whose
named database simply does not exist is still treated as the tool used on its own.

What a person does: copy `watcher.db_path` from the settings of the login that runs the watcher
(`mousereach-watch-status` there prints it on its first line) into the `watcher` section of the
refused login's `~/.mousereach/config.json`, or set it in the Watcher Control panel's settings.
On the processing server, check every login's `watcher` section for `"mode":
"processing_server"` too: a login without it is not refused (rule 4).
Tests: `tests/test_watcher_db_must_be_named.py`, `tests/test_route_cli_db.py`.

## publication locks are set and lifted on the processing server only

*Exception, see "a publication lock is a record beside the filed results that every machine honors": the lock is known to every machine, not one only.*

A publication lock (`mousereach-crystallize`, state `crystallized`) is written only to the
watcher database of the machine that runs the command, and only that machine's version scan
reads it. Videos are filed and re-run by the machine that analyses them -- the processing
server. A lock made on a pose-only GPU PC landed in a database whose rows mean "pose handed on",
protected nothing, and looked done. Now `mousereach-crystallize` (except `--list`),
`mousereach-uncrystallize` and the Pipeline Dashboard's Lock / Unlock buttons refuse unless the
machine's `watcher.mode` is `processing_server`; a GPU PC with `watcher.also_process` on (a lab
with no processing server) may lock, with a printed note that the lock is known to that machine
only. An unreadable configuration refuses. The rule and its reason are in
`pipeline/versions.py` `publication_lock_gate`. Tests: `tests/test_publication_lock_gate.py`.

## a publication lock is a record beside the filed results that every machine honors

The lock above still lived only in the database of the machine that ran the command: another
analyzing machine never saw it, and a lock written into the wrong database protected nothing.
Now `mousereach-crystallize` (and the dashboard's Lock button) first writes
`<video>_crystallized.json` into the folder the video is filed in -- the one place every machine
reads -- and only then sets this machine's row to `crystallized`
(`pipeline/publication_lock.py`). The record holds the label, who locked it and when. It is
written to a temporary dot-name and renamed into place, so a reader sees no record or a whole
one; no folder is created for it, and a video whose filed results are not in its filed folder is
not locked (reported, exit code 1). `mousereach-uncrystallize` removes the record first and then
unlocks the row; a record that cannot be removed leaves the video locked (reported, exit 1).

Every machine honors the record, whatever machine set it:

- the version scan reads the records from the same listing of the filed tree it already makes
  and never marks a video with one for a re-run (counted as `locked_by_record`; when the listing
  failed it checks each video's record);
- the start of a re-run (`_reprocess_video`) refuses a video with a record or a locked row and
  puts its row back to `archived` -- whichever writer marked it `outdated` (the version scan,
  the dashboard's Re-run, the re-pose path);
- no re-pose request is published for it;
- filing (the watcher's and the command's) refuses to move anything into a folder holding the
  video's record, so locked results are never replaced;
- `db.crystallized_refusal`, which route-to-queue, the review return, the quality-hold release,
  the version scan's mislabel divert, bring-current and the kinematic-version backfill ask
  before moving or rewriting anything, reads the row AND the record (with or without a
  database);
- the dashboard's Re-run button, `mousereach-repose-videos` and `mousereach-watch-process-animal`
  refuse (process-animal skips the video even when this machine has no row for it).

A record that exists but cannot be read still locks; a folder that cannot be checked (an
unreachable share) counts as locked, and the caller refuses. `mousereach-crystallize --list`
also lists records with no locked row on this machine. Tests:
`tests/test_publication_lock_record.py`.

## mousereach-reconcile sees a bundle parked for a new pose

`mousereach-repose-videos` takes a held video's review bundle out of its queue as one rename to
`Processing/Repose_Queue/_parked/<video>/`, and during the re-pose round trip that folder holds
the video's only copy. No reader named the folder, so `mousereach-reconcile` reported such a
video nowhere. It now reads the parked folder as a place: with a re-pose request in the queue or
in flight (or the new pose back in the posed folder) the video is "waiting for machine"; with no
request -- a re-pose run that stopped after parking -- it is "needs person", with the instruction
to run `mousereach-repose-videos` again for it (that run finishes from the parked folder); when a
GPU node gave up on the request it is also "needs person", naming the `<video>.failed.json` in
the re-pose queue instead (running the command again would be refused, the row being marked); and a
parked copy still there after the video was filed or held again is named in the video's detail.

Not changed here (follow-ups): the census and the Pipeline Dashboard's scan do not yet name the
parked folder; a stopped re-pose run still leaves the video's row saying it is in its review
queue; and nothing yet removes a parked folder once the re-posed video has been filed. Test:
`tests/test_reconcile.py` (the `parked` tests).

## the backup leaves out claim folders and half-written files

The backup (`mousereach-backup`, and the Watcher Control panel's "Back up now") is add-only:
whatever it copies once stays on the backup for good. It leaves out the claim markers of returns from review (`.return_claims`), each machine's liveness report (`.node_status`), files
still being written (`*.part`, `*.partial`) and SQLite rollback journals (`*.db-journal`): restored, a claim marker blocks every other machine from that video, a status report makes a
dead machine look alive, and a journal makes SQLite undo writes that finished long ago. In `watcher/backup.py` `_sync_dir`, robocopy leaves out the folders `.claims`, `.return_claims`
and `.node_status` and the files `*.tmp`, `*.part`, `*.partial`, `*.db-journal` and `*.db-shm`.
The hand-over folders `.inflight` and `.incoming` and SQLite `*-wal` files are still copied:
they hold real data. Nothing already on the backup is removed (the backup is add-only by design), so
a backup made before this change may still hold such files; the restore steps below say to
delete a restored `*.db-journal` before opening its database and to run `mousereach-reconcile`
after any restore.

The panel's "Back up now" built its own backup from the two folder boxes and ignored
`backup.sync_dirs` and the time limit, so it copied the full default scope; it also said
"Backup complete." when a folder failed. It now builds the backup through the same function as
the command (`backup.watcher_from_config`) and says "Backup INCOMPLETE" when a folder did not
copy completely. "Save backup settings" changes only the switch and the two folders, not the rest of the `backup` section (`sync_dirs`, the timings).
Test: `tests/test_backup_leaves_out_state.py`.

**What it copies.** The folders listed in `backup.sync_dirs` in
`~/.mousereach/config.json` (paths relative to `backup.source_root`), or the
built-in default list when that is not set. New and changed files are copied;
a file that is later moved or deleted on the source stays on the backup, at
every place it passed through. Nothing on the backup is ever removed.

**What it never copies, and why.** These are machine state or files still
being written, and a copy of them would be wrong the moment it is restored:

| Left out | What it is | Why a restored copy would do harm |
|---|---|---|
| `.claims`, `.return_claims` folders | "this machine is working on that video" markers | a restored marker blocks every other machine from the video |
| `.node_status` folder | each machine's "I was alive at this time" report | a restored report makes a dead machine look alive |
| `*.tmp`, `*.part`, `*.partial` | a file another job is still writing | a truncated file under a name nothing reads; the finished file is copied next run |
| `*.db-journal` | SQLite's record of a write in progress | restored beside its database, SQLite "undoes" writes that in fact finished long ago |
| `*.db-shm` | an index SQLite rebuilds itself | none needed |
| `__pycache__`, `.git`, `.pytest_cache`, `pytest-cache-files-*`, `*.pyc` | code and test leftovers | not data |

Still copied on purpose: the `.inflight` and `.incoming` folders (they hold real
videos in the middle of a hand-over -- possibly the only copy at that moment) and
SQLite `*-wal` files (they hold finished writes not yet folded into the `.db`
file; a database restored without its `-wal` loses them).

**The panel button.** Watcher Control -> Backups -> "Back up now" runs the same
backup as `mousereach-backup --once`, with the same scope (`backup.sync_dirs`)
and time limit, using the two folders typed in the panel. When a folder did not
copy completely the panel says "Backup INCOMPLETE" (the watcher log names the
files); run it again. "Save backup settings" changes only the on/off switch and
the two folders; the scope and the other backup settings in the config file are
kept.

**Restoring from the backup.** A restore gives you FILES, not the pipeline's
state. Do it in this order:

1. Stop the watcher on every machine that uses the restored folders.
2. Copy the files back.
3. Before opening any restored database (`*.db`), delete any `*.db-journal`
   file beside it. Backups made before this rule may still hold one, and
   SQLite would use it to undo finished writes.
4. Run `mousereach-reconcile` and read what it reports. Be aware: a restore
   can put a video in two places (its filed copy, and an old copy restored
   into a waiting or review-queue folder it passed through). Reconcile calls
   such a video done because its filed copy is complete; it does not point
   at the old copy. So after a restore, a copy of an already-filed video in a
   waiting or queue folder is an old one from the backup, not new work.
5. Start the watchers again.

## a file released from quarantine is taken back in

A file whose name the watcher cannot read is moved to the quarantine folder (a note
`<file>.quarantine.json` beside it says why) and keeps its row in the watcher database in state
'quarantined'. Both intake scans skipped every file that already had a row, so a file released
under its OLD name -- the Quarantine tab pre-fills the old name, and a name can become valid when
a validator rule is corrected -- stayed in the intake folder for ever, although the tab had said
"the watcher will pick it up". Only a new name made a new row.

Now (`watcher/state.py`, `_recheck_released_collage` / `_recheck_released_single`): when an
intake scan finds a file whose row is 'quarantined' (a single only once its copy has finished,
the same stability wait as any new single), it checks the name again. A valid name takes the
state machine's own 'quarantined' -> 'validated' step, with the date, animals and tray read from
the name and the old error cleared, and the video goes on like any new one. A name that is still
invalid is quarantined again, with a fresh note, exactly as a new file would be. If the check itself fails (for example the database cannot be written), the watcher log
gets a WARNING naming the file, the rest of the scan goes on, and the file is tried again on the
next poll.

The Quarantine tab's "Release selected" now checks the corrected name with the rules of the
intake chosen under "Release to" BEFORE moving anything (`validator.release_from_quarantine`).
A name that intake cannot read is refused: the file and its note stay in quarantine, and the
message says what is wrong and, where it can, suggests a corrected name. The old name is not
refused -- it may be valid now. A file of the same name already in the intake folder also stops
the release; nothing is overwritten. Tests: `tests/test_quarantine_release_is_taken_back.py`.

How to release a quarantined file (the "Quarantine" panel of the MouseReach window):
1. Click Refresh. Each held file is listed with the reason it was held.
2. In "Corrected name", type the name the file should have (or leave it, if the name is fine
   now). A single-animal video is named `YYYYMMDD_<animal>_<tray><run>.mp4`; a whole-tray
   recording `YYYYMMDD_<eight animals, comma-separated>_<tray><run>.mkv`.
3. Under "Release to", pick the single-animal intake for a one-mouse video or the collage intake
   for a whole-tray recording.
4. Click "Release selected". If the name is refused, the message says why; fix the name and try
   again. Once released, the watcher takes the file in on its next scan.

Not changed here (follow-ups): `mousereach-watch-quarantine --list` reads the quarantined rows
of the watcher database of the machine it runs on, not the quarantine folder. So it does not list
a file another machine quarantined (each machine keeps its own rows; the folder is shared), and
it still lists a file already released under a NEW name, because the row of the old name stays
'quarantined' (the new name is a new video to the watcher). The Quarantine panel lists the
quarantine folder itself and is the accurate view.

## mousereach-watch-quarantine --release works

`mousereach-watch-quarantine --release FILE` imported a class that does not exist in
`watcher/validator.py`, so it printed an import error and exited 1 every time; it also had no way
to say which intake the file should go back to. It is now `--release FILE --to single|collage
[--as NEW_NAME]` and calls the same routine as the Quarantine tab
(`validator.release_from_quarantine`): the name is checked with the chosen intake's rules before
anything moves, nothing in the intake folder is overwritten, and a refusal exits 1 with the
reason. The usage is in docs/CLI_REFERENCE.md. Test: `tests/test_quarantine_release_cli.py`.

The Quarantine panel (its own panel in the MouseReach window, named "Quarantine") does the
same release with buttons and is the easier way. `--release` uses the same routine:

- `FILE` is the name of the file in the quarantine folder (as the Quarantine
  panel shows it, or as it appears in that folder). `--to` is required: it says which intake folder the file goes
  back to, and which naming rules the name must pass.
- The name (`--as NEW_NAME`, or the file's own name) is checked BEFORE anything
  moves. If the chosen intake cannot read it, nothing moves; the error says
  what is wrong and, where it can, suggests a corrected name. The old name is
  allowed -- it may be valid now.
- A file of that name already in the intake folder stops the release; nothing
  is overwritten.
- On success the file is in the intake folder, its `.quarantine.json` note is
  removed, and the watcher takes it in on its next scan. The command exits 0;
  any refusal exits 1.

Example: `mousereach-watch-quarantine --release 20250101_badname.mp4 --to single --as 20250101_ABC0101_P1.mp4`

## filing is one step, and nothing half-copied or half-filed looks complete

**A copy is never half a file under the real name.** Every copy the watcher makes
(`transfer.safe_copy`: intake, staging, re-runs, the pose queue) is written first as
`<name>.part` beside the destination, checked for size, and only then renamed onto the real
name in one step. If the copy is cut off part-way -- the program stopped, the machine
restarted, the network share dropped -- what is left is a `<name>.part` file, never a short
video under the video's own name that a later pass would take for the real thing and send for
pose. A failed copy removes its `.part` file. A `.part` (or `.tmp` / `.partial`) file left
behind by a crash is ignored by every step that picks up a video's files; it can be deleted
by hand once nothing is copying.

**Which files belong to a video: one rule, used by every step that moves files.** A video's
files are `<video>.mp4`, `<video>_<something>.json` and `<video>DLC_<model>.h5`. Filing,
intake, staging, the re-run copy-down, the clean-ups after filing, the bring-current helper
and the old segmentation triage mover do not take "every file whose name starts with the video's name": tray numbers can have more than one digit, so `..._P1` would also take `..._P10`'s files and move or delete them with its own. All of the steps just listed ask one function
(`pipeline.fsutil.files_of_video`): the character right after the video's name must be `.`,
`_` or `D`, and an unfinished copy (`.part`, `.tmp`, `.partial`) is never one of the files.
The review queues' routing (`review_routing._bundle_files`) now uses the same function, so an
unfinished copy is never carried into a review bundle either. Steps that only LOOK for a file
(for example the review windows finding a pose file) still search by name pattern; they move
nothing. Not converted yet (a known leftover): the per-step command-line tools that advance or
triage one stage's files (the reach and outcome steps' own batch, advance and triage commands)
and the re-pose helper (`mousereach-repose-videos`) still take files by the bare name prefix.
The watcher does not use them to move a video's files.

**Finding one video's files in a big folder asks the folder for that video's names only.**
A cohort's filed videos sit in one flat folder (the biggest holds tens of thousands of
entries), and Python can only list a folder whole: it reads every entry over the network share
and picks out the video's afterwards, which took 4 to 7 seconds per listing. Filing a video
used to list the filed folder 13 times (once to see whether the video was filed before, once
per replaced file to look for temporary files a crash left), so 95 MB that copy in under two
seconds took 50 to 65 seconds, nearly all of it spent reading the folder. Now the folder is
asked only for names that START WITH the video's name (`pipeline.fsutil.entries_starting_with`,
a Windows name-pattern request the file server answers itself: about 0.2 seconds on the
biggest folder), and the exact rule above (`is_file_of_video`: the next character must be `.`,
`_` or `D`) is then applied to what came back, so `..._P1` still never takes `..._P10`.
The server's answer is only a first filter: it may hold more names than the rule accepts (it
ignores upper and lower case, for one), never fewer, and the rule decides. Where the server
filter cannot be used -- not a Windows machine, the call failed, the folder does not exist or
is not a folder -- the whole folder is listed as before and gives the same files and the
same errors. A filing now lists the filed folder by name twice (once to find the video's files,
once for the temporary files of every replaced file together) and a re-filing three times (the
last one, after the copies are made, checks that nothing changed meanwhile). The same request is
used wherever the watcher looks for ONE video's files in a big shared folder: the posed-video
folder (intake, and the clean-up after filing: `_get_associated_files`; the pose lookups in
`state.py`, `review_return.py`, `run_one.py` and the "not posed" check) and a cohort's filed folder
(a filed video's re-run copy-down `_reprocess_copy_set`, the pose lookup `locate.resolve_pose_input`,
`archived_pose_candidates`, and a re-pose request's `declared_pose_in_archive`). Pattern searches
such as `<video>DLC*.h5` go through `pipeline.fsutil.glob_in_folder`, which returns what
`Path.glob` returns.

What still reads a folder whole, because it needs every entry or is not on the watcher's per-video
path: the scans that find work (the posed-folder intake scan and sweep, the review queues' return
scan, the dashboard's folder counts, the hand-score walk over filed outcomes, the version scan,
the cohort exports) and the walk of the whole Analyzed tree (`pipeline.analyzed_tree.iter_files`)
that a returning legacy review bundle and `archived_pose_candidates` fall back to when the
video's own folder holds no pose; they run rarely, one video at a time. The review windows
(`review/`, `segmentation/`, `reach/`, `outcomes/`) find a video's pose file beside the video by
`glob` in the folder a person opened (a bundle or the Processing folder), and the ground-truth and
unified-review tools find a video by a recursive `glob` under the Processing root; these run
when a person opens one video, not in the watcher, and are not changed.
A name request is also not used when the folder's path plus the name reaches 260 characters:
the whole folder is listed then, as before.

**Filing is one step: the filed folder holds the old results or the new ones, never a mix.**
When a finished video is filed into its Analyzed cohort folder -- the first time, or again
after a re-run -- nothing in that folder changes until every new file is already there:

1. Every new file is first COPIED into the cohort folder under a temporary name that starts
   with a dot and ends in `.tmp` (for example `.<video>_reaches.json.k3j9x.tmp`). No step of
   the pipeline and no import takes such a file for one of the video's files. If any copy
   fails (a full disk, the share dropping, a file held open), the copies are removed again,
   nothing in the cohort folder has changed, and every file stays in the local Processing
   folder.
2. On a re-run, a copy of each earlier file about to be replaced is put in `Analyzed/Archive`
   (checked byte for byte), while the earlier file itself stays where it is. If that fails,
   the copies from step 1 are removed and nothing has changed.
3. Then the files are switched by renaming them inside the cohort folder, which takes
   milliseconds: the earlier features file and processing manifest are taken out of sight
   first, then each new file takes its place, the new `<video>_processing_manifest.json`
   second to last and the new `<video>_features.json` last. If one rename fails, the renames
   already done are undone, so the earlier results stand again as they were.
4. Only then are the replaced files dropped (their copy is in the Archive) and the local copies
   in Processing deleted, the features file first. The first local copy that cannot be deleted
   stops this and makes the attempt count as failed; the next attempt finds everything already
   filed and only deletes what is left.

After a failed attempt the watcher tries again after 1 minute, then 5, 15 and 60 minutes.
WHY: the features file is what the nightly database import takes from the filed folder and
what the watcher reads as "this video is filed". Moving the earlier files into the Archive first and then the new ones in one by one would let one file that would not move leave the cohort folder with some new files and some missing -- neither the old results nor the
new -- until a retry up to an hour later. During the renames of step 3 there is no features
file in the folder, so a reader that takes a video by its features file (as the nightly
database import does) finds none at that moment, rather than one beside a mix.

What is left (a known limit): if the program is killed outright during the renames of step 3
(power cut, ended from Task Manager), the cohort folder can hold part of the new files and no
features file. Nothing is lost: the earlier results are in `Analyzed/Archive`, every new file
is still in Processing, and the watcher's retry after it restarts files the rest. Temporary
`.tmp` files left by such a stop are removed by the next filing of the same video (only the
temporary files of the names that filing replaces: a review window may be saving another file of the
video through a temporary file of its own at that moment).

**The features file is written whole or not at all.** Kinematics write
`<video>_features.json` in Processing to a temporary file and swap it in, as every other
output is written. Before, it was written in place, so a crash, a full disk or a value that
could not be written stopped part-way left a cut-off features file (or emptied the previous
one). Now the earlier file stays exactly as it was, and the video is held with the reason.

**Filing by hand (`mousereach-archive`) files only what the watcher has passed.** The command does not file a video on the verdict written into its three stage files alone. The quality
triage writes that verdict before the hand-score comparison, the review gate and kinematics
run, so a video the watcher was holding for its hand scores, or one with no kinematics, would read as approved and could be filed -- and filed means done for good; it could also run beside the watcher's own filing of the same video, or move the files and record nothing when the row was not 'processed'. So the command refuses, moving nothing, while the watcher is
running on the machine (or that cannot be checked), when this machine's watcher database has
the video in any state but 'processed', and when the features file is missing or older than
the stage outputs beside it. A filing it cannot record in a database that knows the video
exits with code 1. The watcher's own filing does not go through these command checks; it has
its own (below). `docs/CLI_REFERENCE.md` lists the exact refusals.

*Correction (later): "or that cannot be checked" was not what the code did.* When people work
in their own Windows logins on the machine that runs the watcher, and the watcher runs in
another login, Windows refuses to show the watcher's command line to them (AccessDenied); the check skipped such a program, found "no watcher", and the command
filed beside the live watcher. Now the command asks `health.watcher_presence`, which answers
running / not running / cannot tell:

- the machine-wide one-watcher lock (`singleton.watcher_lock_exists`; it only looks, it never
  creates the lock) is held, or Windows refuses this login access to it -> running;
- a watcher's command line is found -> running;
- a Python or MouseReach program's command line cannot be read -> cannot tell, which the
  command treats as running and refuses, naming the program ids -- unless the lock check said
  the lock does not exist: every way of starting a watcher (`mousereach-watch`, the Watcher
  Control panel's Start and Run Once) takes that lock, so then no watcher runs;
- the programs cannot be listed at all -> cannot tell (refused).

The command also refuses when this login's settings cannot NAME the watcher database (see
"a login that cannot name the watcher database refuses" above) instead of judging the video on
its files alone. Tests: `tests/test_archive_refuses_when_watcher_cannot_be_seen.py`,
`tests/test_archive_command_files_only_passed.py`.

**The watcher's own filing step checks that the kinematics are this run's.** The step that
files a 'processed' video does not check only that a `<video>_features.json` is in the Processing folder. A re-run copies the filed generation down, the old features file
included, so a re-run whose kinematics then failed could still show one, so the features file must also be at least as new as the video's segments, reaches and outcomes files and as
the start of the run; otherwise the video is marked failed with "not filed: no kinematics"
and the reason, and nothing moves. And a failed video cannot be reset straight to
'processed' (`mousereach-watch-reprocess --from-step processed` is gone): 'processed' means
"passed every check, file it", so a failed video re-runs from 'processing' or earlier and
earns it again. The same now holds for a row coming back from 'unresolvable' (this machine
had no file for it): it can go back to 'processing' or earlier, never straight to
'processed'.

Not done yet (a known leftover): the filing step does not ask the review gate again, and
does not look for the record of the hand-score comparison itself; it relies on 'processed'
having been reached through those checks. A person's reset of a failed video and a row coming
back from 'unresolvable' can no longer skip them. Startup recovery of a video whose files sit
in a machine's pose queue with no database row still records it as 'processed' when the
outputs are there; such a video is filed only if its own features file and its own manifest
are beside them (the checks above), but the gate is not asked again.

**Intake takes in all of a video's files or none.** When the processing server takes a posed
video into its Processing folder, it copies the video, its pose and any other file of the
video. It does not carry on when at least one file copied: a run without its `.mp4` would run the outcome step with its video checks silently off, a review bundle it routed would have no video for the reviewer, and after filing the clean-up would delete the posed copy. If any file fails to
copy -- one of them, or every one of them as on a full disk -- the copies just made are removed (the posed originals are untouched), the row is set to
'unresolvable' with the reason "posed files not all in the posed folder when intake looked
(failed to copy <file> ...; attempt N of M ...)", and the posed claim is let go. A failed copy
is a problem of the disk, the network or a lock, not of the video, so at first it is not marked
failed. The posed-folder scan puts the row back in line for intake, but not before about an
hour has passed since the failed attempt: the files are all in the posed folder, so without
that wait every pass would copy the whole video over the share and delete it again, for as
long as the cause lasts (a full disk does not fix itself). Each attempt is counted. When the
last attempt allowed by `watcher.max_retries` (3 unless set) also fails, the row is marked
'failed' with the reason "intake failed to copy <file> on N attempt(s) ... no more automatic
tries" and the command to run once the cause is fixed. Nothing picks a row in that state up by
itself; `mousereach-watch-status` lists it. What to do: free disk space on the processing
server, check the share, or close the program holding the file open; then run
`mousereach-watch-reprocess --from-step dlc_complete <video>`. While it is waiting between
attempts, `mousereach-watch-unresolvable --list` shows it. These attempts count toward the same
retry limit as a failed run of the video (the row's error count); a reprocess resets that count.
network share) is fixed.

**A Pillar tray's outcome step never runs without its video.** Two of the outcome cascade's
checks read the video's pixels (the check that a "displaced" pellet really arrived at its
landing spot, and the check for a pellet lost in the paw's shadow). Without the video beside
the pose they do nothing, so the same pose could give a different answer depending on whether
the `.mp4` happened to be there. Now, before the outcome step on a Pillar tray, the watcher
makes sure `<video>.mp4` is in its Processing folder: if not, it looks where the video can be
on this machine (the recorded path, the posed folder, a review bundle, the filed cohort
folder) and COPIES it in -- a filed or queued copy is never moved. If the video is nowhere on
this machine, the row is set to 'unresolvable' with the reason "no <video>.mp4 on this node",
nothing is analysed, and the posed-folder scan puts it back in line for intake by itself as
soon as the video and its pose are both in the posed folder (the same rule as for an intake
that found the posed files incomplete). `mousereach-watch-unresolvable --list` shows such
videos meanwhile. Every outcomes file now also records `"cv_video": "found"` or `"missing"`.

**After filing, a posed file is deleted only if the same file was filed.** Once a video is
filed, the processing server removes its copy from the shared posed folder. That copy can be
the only single-animal copy of the video. Now each posed file is deleted only when a file of
the same name and size is in the filed cohort folder. A posed file without one stays, the
video's posed claim stays with it (so no other machine takes it in again), and the log says
"kept posed <file>: no same-size copy in the filed folder". Such a file needs a person: check
the filed folder, and delete the posed copy by hand once the filed one is confirmed.

**A video is not filed without the provenance of its run.** Every run writes
`<video>_processing_manifest.json` (which model and which algorithm versions made each
output) before kinematics, and kinematics stamp their own version onto it. Before, a manifest
that could not be written was set aside and the video was filed without one, so the version
scan only counted it as "no manifest" and never checked it; and a stamp that could not be
written left a filed manifest saying kinematics never ran, which the scan read as "unrecorded"
and re-ran the video from segmentation. Now either failure holds the video as failed, not
filed, with the reason "no provenance manifest of this run" or "the kinematic version could
not be stamped on the provenance manifest"; the failed-video retry runs it again. The filing
step also refuses a video with no manifest in Processing. A manifest already in the filed
folder counts only when it is this run's, that is, not older than the features file being
filed (kinematics stamp the manifest after writing the features file, and filing keeps file
times). WHY: the filed folder normally holds the PREVIOUS run's manifest, and accepting it
filed a run that had none of its own beside the old provenance, so the version scan read the
old versions.

**The version scan names the filed videos it cannot check.** A filed video with no
`<video>_processing_manifest.json` has no recorded versions, so the version scan can never
find it out of date: a newer algorithm never reaches it. The scan does more than count such a video:

- the scan's log line says how many there are and names them (the first 50, then "and N
  more"), and `mousereach-version-check` lists them under "Filed videos with no processing
  manifest";
- the watcher rewrites the attention list `<NAS root>/attention/<machine>_filed_without_manifest.json`
  after every version scan, one item per video (on every machine that runs the version scan:
  the processing server, and a graphics-card PC whose `watcher.also_process` is on; writing
  the list never stops that scan from going on to ask for re-poses), shown in the Pipeline Dashboard's red panel.
  What to do for one: press **Re-run video** for it in the Pipeline Dashboard; it is run again
  from segmentation and filed with a manifest, and it leaves the list at the next scan. That re-run may ask some of the video's review questions again: after the new cut each earlier answer is placed on its pellet by its frames, and one that cannot be placed is asked again with it shown. The
  scan itself does not re-run such a video (it does not know which versions made it);
- a video is named only when the scan's listing of the Analyzed tree shows its features file
  filed and no manifest beside it; a scan that could not list the tree, or listed nothing (a
  share hiccup, a missing folder), leaves the list as it was, because then every filed video
  looks as if it had no manifest.

A video with no manifest but a saved review or ground truth its kinematics have not applied is
not on the list: the scan already re-runs its kinematics, which writes a manifest.

A stage the manifest never recorded a version for counts like an out-of-date one AT ITS OWN
stage: a manifest missing only its kinematics version re-runs kinematics only, one missing
the reach detector's version re-runs from reach detection (tests/test_version_scan_start_stage.py).

## the kinematics carry an earlier swipe-measure definition (extractor 2.6.0)

**What changed.** Every reach's `extended` block now also holds nine `legacy_swipe_*`
values (`kinematics/core/legacy_swipe.py`; columns and formulas in
`docs/KINEMATICS_FIELDS.md` section 6.8). They reproduce an earlier program's per-swipe
numbers -- breadth, length, area, path length, speed, duration in frames, path over
frames -- with that program's own per-frame test and formulas, applied inside each
reach the reach detector found. They exist so analyses built on those numbers can be
continued with new data. Nothing else in the features file changes: reaches, outcomes,
causal reaches and every other value are what extractor 2.5.0 gives.

**Where they go.** Into `<video>_features.json` with the rest of the `extended` block,
so anything that carries that block carries them. The per-session "Total Swipes" of
the earlier definition is not written: it counts reaches across all the videos of a
session, so it is derived downstream from the per-reach rows.

**Never a reason to hold a video, except a real failure.** A pose without the
`Reference` point, or with no `Reference` position at the segment's first frame, gives
the nine values empty and the video goes on. Any other error in them is a kinematics
problem like any other: nothing is written and the video is held.

**Version and deployment -- read before deploying.** The extractor is 2.6.0. 2.5.0 was
never declared in `pipeline_versions.json` (the declaration still says 2.4.0), but
output stamped 2.5.0 without these columns already exists outside the pipeline, so the
added columns get their own number rather than sharing 2.5.0. Deploy and declare
2.6.0 directly, with no compatible versions (2.4.0 needs the 2.5.0 recalculation
anyway): one kinematics recalculation of the filed Pillar videos then brings both the
2.5.0 changes and these columns. The rule from 2.5.0 still applies: deploying the code
and declaring `kinematic_extractor: 2.6.0` go together. Do NOT declare 2.5.0 compatible
with 2.6.0: rows stamped 2.5.0 would then keep their missing columns for good.

**Kinematics-only re-runs.** These values are measurements, not decisions, so a
kinematics-only re-run of a filed video (previous section) adds them and keeps the
filed reaches, outcomes and causal reaches exactly as before.

**Also in 2.6.0: one frame convention.** This was folded into 2.6.0
before 2.6.0 was declared or deployed, so no 2.6.0 output exists without it, and the
version stays 2.6.0. A window of frames is its first and last frame, both included.
Every reader now uses that convention (`causal_review_io.reach_file_segment_span`).
The reaches file stores each segment's end as the next pellet's first frame, and the
kinematics read that as the segment's last frame. So every segment-level value
(attention, body/posture, quality, and the pellet window behind the `legacy_swipe_*`
threshold line) took in one frame of the next pellet. Each pellet's
`segment_duration_sec` and `time_to_outcome_sec` were one frame long, and the
features file's segment `end_frame` was the next pellet's first frame. It is now the
pellet's last frame, as in the outcomes file. The pellet-position window ("before the
first reach") also took in the first reach's start frame; it now ends at the frame
before, and a pellet with no reach uses exactly its first 30 frames (it was 31). The
review windows that draw a pellet's track from a features file read its frames through
`causal_review_io.features_segment_span`, so files from before and after 2.6.0 both
show the whole pellet and nothing more.

A reach's `duration_frames` is counted from its frames (`end - start + 1`), not copied: copying would leave reaches a person moved or added in the reach review
window, and every ground-truth or reviewer-typed reach, one frame short. The reach review window also keeps the algorithm's start and end each on their own when a
person moves them. Its ground-truth export writes them (`original_start_frame` /
`original_end_frame`). Reach start and end frames
themselves are unchanged, so a kinematics-only re-run keeps every filed decision.
Details: `docs/KINEMATICS_FIELDS.md` section 3, "One frame convention".

## one rule for "has something to triage" and "waits for its segmentation"

The review window, the review gate and the watcher's return scan do not carry their own copies of two rules (copies can disagree). Each rule lives once, in
`src/mousereach/review/triage_status.py`, and every one of them calls it:

- **Has something to triage** (`triaged_in_range`, `bundle_triage`): a segment the outcome
  detector flagged, or a touched pellet with no causal reach. A missing reach-assignment file skips
  only the second test. A flag on a segment the segmentation does not have is ignored everywhere,
  with a warning in the log.
- **Waits for its segmentation** (`held_for_segmentation`): the segmentation failed, or its file is
  missing or unreadable, and nobody has released it from that: no clear marker
  (`deep_review_cleared`; the marker only, as the gate reads it) and no ground truth certifying the
  whole video (the gate passes such a video clean even with a failed segmentation).

What an operator sees:

- A flagged video with no reach-assignment file is offered in the triage window.
- A triage bundle with an unreadable segments file is not offered in the window; the return scan
  moves it to deep review. A video whose failed segmentation a person cleared, and which still has
  unanswered pellets, IS offered in triage (before, neither side picked it up).
- A triage bundle whose only flags name segments that do not exist is returned to the pipeline by
  the next return scan, like an answered bundle, and its checks run again. Before, it stayed in the
  triage queue for ever. The first scan after this change returns every such bundle already
  waiting.
- `mousereach-route-to-queue --queue triage` refuses (nothing moves) when none of the requested
  segments exists and the video has no unanswered flagged segment.

Tests: `tests/test_one_rule_for_triage_and_held_segmentation.py`.

## every check reads every copy of a person's review

A video's review can exist in several copies: the one in a review bundle, the one beside the
video (in the processing folder, or the filed folder), and the durable copy in
`review_records/reviews/`. The review window and the results step always read **every** copy,
taking for each pellet the newest answer or "are you sure?" recheck a person gave about its frames
(`causal_review_io.effective_review`). The pipeline side does not pick ONE copy by file time (the two sides could disagree about which pellets are answered):

- The review gate and the return scan (`triage_status`), the hand-score check, and
  `mousereach-route-to-queue` read every copy merged. A pellet answered in any copy is not asked
  again; a pellet reopened in any copy is open everywhere.
- `mousereach-route-to-queue` (and its "are you sure?" reopen) REFUSES the video, moving and
  writing nothing, when a copy of its review exists but cannot be read (cut off, not JSON, a read
  error on the shared drive): that copy may be the only one holding a person's answer, and reading
  around it would send the person the same question again. The result says "its review or cuts
  could not be read" with the error; fix or restore that copy (backups are in
  `Archive/manual_corrections/`) and route again. The review window and the return scan still read
  the copies they can and name the unreadable one in their log.
- When a bundle leaves its queue, its review is MERGED into the durable copy, never written over
  it (`review_return._ensure_durable_review`). Re-staging a bundle merges the same way
  (`staging._restore_review_into_bundle`). The merge keeps every record's other fields from
  whichever copy has them (a "this segment is really pellet N" record survives), but only from a
  record that is not older than the one chosen, and a mislabel is left out wherever a newer answer
  about the same frames does not repeat it (a later open-pellet record never cancels one: it says
  nothing about the pellet). The hand-score check and the release check read mislabels by the same
  rule (`causal_review_io.mislabel_records`). When the
  durable copy is the newer save it keeps ALL of its own fields besides the per-pellet records --
  reviewer, time, and anything else a person wrote at the top of the review, such as notes -- so
  an older bundle copy never replaces newer text. The durable copy is backed up to
  `Archive/manual_corrections/<name>.before_return_merge_<time>.durable` before it is replaced
  (no backup, no replacement). Re-staging backs the bundle's own copy up the same way, to
  `<name>.before_restore_merge_<time>.bundle`, before merging the other copies into it, so an
  answer the merge put aside (an older one, or one saved without a time) can be recovered.
- An "are you sure?" reopen (`route_cli.reopen_answered`) writes the reopened pellet into both the
  copy in the video's folder and the durable copy, after backing each up under its own name
  (`<name>.before_recheck_<time>.travelling` and `.durable`). When the answer being reopened was
  held only by the durable copy and the video's folder has no review file, the reopen CREATES
  `<video>_causal_review.json` there, holding only the reopened pellets -- for a filed video, a new
  file in its filed folder.
- The return scan re-reads a bundle's status when the durable copy changes, not only when the
  bundle's own files change. A change to the filed folder's copy or the other queue's copy alone
  is not noticed until the bundle's files, its ground truth or the durable copy change too; the
  review window saves into the bundle and the durable copy, so a save is always noticed.
- The file name recorded in a run's manifest as "the review applied" is chosen as before, so this
  change does not by itself make filed videos run again.

What an operator may see after this is installed: a triage bundle whose open pellets were already
answered in the durable copy is returned by the next scan; a bundle whose pellet was reopened in
the durable copy stays in triage until that pellet is answered again.

Tests: `tests/test_every_check_reads_every_review_copy.py`.

## the "Run Pipeline" tab runs the watcher's own pass

**What a person sees.** The "Run Pipeline" tab of the `mousereach` window has one
button, **Run the pipeline now**. Pressing it runs one pass of this machine's watcher over
everything waiting on this machine, then stops: the same code as **Run Once** on the
Watcher Control tab and as `mousereach-watch --once`. No automatic watcher needs to be
running.

**What the pass does depends on this machine's role** (`watcher.mode` in
`~/.mousereach/config.json`; the tab names it in bold under the status line):

- On a **pose-only graphics-card PC** (`dlc_pc` with `also_process` false) the pass is the
  pose pass: it cuts waiting recordings into single-animal videos, poses them and hands each
  pose to the processing machine (`Processing/Posed`). It does not segment, analyse or file
  anything; pressing the button there never analyses a video.
- On a graphics-card PC with `also_process` true, it also analyses what it posed and files it,
  as below.
- On the **processing machine** (`processing_server`), as follows.

Each posed video goes through segmentation, reach detection, the outcome cascade,
reach assignment, the quality check, the hand-score comparison and the review gate, in that
order; a video with a problem goes to its review queue (with its watcher record), a video
that passed every check gets its kinematics and is filed, and videos returning from review go
on from where they were sent. The tab shows this machine's videos by state and the most
recent steps, refreshed every few seconds, and after a pass one line about the review queues:
"Review: N video(s) taken back from review, M not finished ..." (see "one press takes back every
finished review, and says how many").

**When it refuses** (the reason appears in a notice): a watcher is already running on this
PC (started from Watcher Control, the command line or a scheduled task -- it is already doing
this work); the watcher is paused by hand or a recording program is open (recording always
wins); a stop was requested (`watcher_stop.flag` is waiting); or the machine is not set up
(use the Setup tab).

**What the tab runs, and why.** The tab runs the watcher's own steps rather than a copy of its own: a separate copy would skip reach assignment, the hand-score check, the gate and the review queue, write no watcher record, swallow errors into a counter, and work in the same Processing folder as the watcher; a bulk Reprocess All would delete every segments, reaches and outcomes file in Processing -- a person's hand-set cuts included. The tab inherits everything that decides what happens to a video from the Watcher Control panel,
so there is one implementation with two ways to start it.

**Choosing which videos go first, from the tab.** The box **Do one animal's videos first**
takes an animal id (for example ABC0101) and **Put first** writes the watcher's own priority
(`<processing_root>/priority_animal.json`, `watcher/priority_animal.py`) -- the same file
`mousereach-watch-prioritize <animal>` writes and the watcher reads. The next passes take that
animal's videos before any other; every step, check, hold and review queue is unchanged. It
stays in force -- for the automatic watcher too, overnight included, and on this machine only --
until **Back to normal order** (or `mousereach-watch-prioritize --clear`) removes it. An id that is not an animal id is refused on the tab and nothing
is written. The tab shows which animal is first now.

**The old controls are kept, switched off.** **Select Specific Files...**, **Clear Selection** and
**Reprocess All...** are still on the tab, greyed out, each with a tooltip saying why. They ran the
chosen (or all) pose files through the old copy of the steps, in whatever folder the files sat
in, with none of the watcher's checks, no review queue and no filing; Reprocess All also deleted
every segments, reaches and outcomes file in Processing. The watcher's pass has no "only these
videos" mode, and what such a mode should do with a video that is already filed, held in a review
queue or crystallized has not been decided, so the buttons do nothing until it is. The per-video
ways to run something by hand that keep every check:

- one animal's videos first: the box above (or `mousereach-watch-prioritize <animal>`), then
  **Run the pipeline now**;
- one video that failed: `mousereach-watch-reprocess <video>` gives it back to the watcher;
- one filed video on new versions: the watcher's version re-run -- change the declared versions
  (Watcher Control tab) or run `mousereach-version-check --mark`; that re-run keeps every
  person's cuts and answers;
- one chosen video through every step: the **Run All Steps** tab, which runs the watcher's own
  steps for that video (see "the Run All Steps tab runs the watcher's own steps" below).

The "Run All Steps" tab runs the watcher's own steps; see "the Run All Steps tab runs the watcher's own steps" below.

## no bulk path replaces a person's cuts with the algorithm's

A person's cuts are a `<video>_segments.json` marked `boundary_source: "human"` (written by the
segmentation fixer). Cuts are frame numbers, valid whatever pose or algorithm version comes next,
and the segmenter keeps such a file when it finds one beside the pose. Three bulk paths could lose them; each is guarded:

- **The versioned supersede move** (used by `mousereach-repose-videos`, by bring-current and by
  filing a re-run over a filed video) archives a person's segments file only when the file
  replacing it is a person's cuts too (a newer re-cut, which makes every result built on the old
  cuts stale; a person's answers follow their frames). Otherwise
  the file stays where it is. So a re-posed filed video keeps its person's cuts in its folder, the
  re-run copies them down, and the segmenter keeps them.
- **Filing** refuses, with the reason "the filed folder of <video> holds a person's cuts ... and
  this run's segments file is not a person's", rather than move algorithm cuts on top of a
  person's. The refusal is decided BEFORE anything moves (a dry run of the supersede move asks
  first), so the filed folder stays exactly as it was: its person's cuts, its reaches, outcomes,
  kinematics and manifest are all still there, nothing goes into `Analyzed/Archive`, and this
  run's files stay in Processing. (Decided after the sweep, the refusal would leave a half-filed
  folder: the old results archived, the new ones still in Processing.) The video is listed in the attention panel (the Pipeline
  Dashboard's red panel) as "filing_held_persons_cuts", from the list
  `<NAS root>/attention/<host>_filing_held_persons_cuts.json`, with what happened; filing it later
  takes it off the list. The watcher keeps trying to file it (60 s, rising to 1 h) and is refused
  the same way each time. There is no button that resolves it yet: a person decides which cuts
  are right with whoever maintains the pipeline. (The watcher's own re-runs copy the person's file
  down and keep it, so this refusal marks a defect, not a routine case.) Bring-current asks the
  same question the same way before it moves anything.
- **The one exception: Easy and Flat trays.** Those trays are never cut: the segmenter gives
  every Easy or Flat video one span covering the whole video, before it looks for a person's
  cuts. So on those trays the supersede move and filing do NOT protect a person's segments file:
  filing replaces it with the algorithm's whole-video span (the old file goes into
  `Analyzed/Archive` like any other replaced output), exactly as filing did before these rules
  existed. WHY: protecting it would refuse every filing of the video for good, since no run can
  ever produce a person's file for such a tray. The review tools treat those trays as uncut
  (the segmentation fixer's queue releases them rather than asking for cuts), so no person's
  cuts are expected there. Cuts a person sets on an Easy or Flat tray are replaced on filing.
- **`mousereach-repose-videos`** refuses a held video whose bundle holds a person's cuts, as it
  refuses one with a saved review (a person is working on it).
- **Bring-current** (`pipeline/reprocess_to_current.py`) copies a person's cuts and the
  deep-review clear marker from beside the filed video into its work folder before any step runs,
  so the segmenter keeps the cuts and the gate does not ask again for a clear a person gave.
- **The review-bundle stager** (`review/staging.py`) keeps a segments file marked
  `boundary_source: "human"` as it is (in the bundle, or copied from beside the filed video for a
  new bundle) and does not run the segmenter.

## bring-current keeps the watcher's rules

Bring-current (`pipeline/reprocess_to_current.py`, run from Python by hand; no console command)
brings one filed video up to the current algorithms in a temporary work folder and, with
`finalize=True`, files the result or holds the video for review. It keeps the same rules as the watcher:

- **Run it on the processing server.** `finalize=True` reads this machine's watcher database.
  It refuses, changing nothing, when the database cannot be read, when the video is crystallized
  (publication-locked), and when the watcher is working on the video (any state but `archived`).
- **The quality check fails closed.** If it cannot run, nothing is finalized and the summary's
  `error` says so.
- **The hand-score comparison runs before the gate**, with the watcher's own check. A disagreeing
  pellet is flagged, so the gate holds the video in triage; a session whose hand scores cannot be
  found is not finalized ("no hand scores found for this session ... held, nothing finalized") --
  it is never filed uncompared. That hold is visible (see the update "bring-current
  files all or nothing" below): it is printed, and with `finalize=True` the video is listed on the
  Pipeline Dashboard's red panel, as every bring-current stop is. Nothing is moved and the filed results stay as they were. When a reviewer's
  note says the cuts number the pellets wrongly, the video is held for manual segmentation.
- **A held video goes through the watcher's router** (`review_gate.route_to_queue`): deep review
  beats triage (no triage copy is made beside a deep-review bundle), a bundle already in a queue
  is never overwritten, the bundle is built out of sight, and the move is recorded in the watcher
  database. The filed results stay in Analyzed until the video is filed again.
- **A "stale outputs" gate answer is reported, never routed.** When the gate finds the reaches
  or outcomes were computed against cuts that no longer exist, the video is neither filed nor
  sent to a review queue (a reviewer must not judge data describing old cuts; the watcher does
  not route that answer either). The summary's `error` reads "not finalized: the gate answered
  'stale_outputs' (...)", and the filed results stay as they were.
- **A clean video is filed only with its features file**, and nothing is pushed to any database:
  the database tool pulls filed results itself. The `sync_db` argument is accepted and ignored.

## hand-run step commands do not write into the filed tree

`mousereach-segment`, `mousereach-detect-reaches`, `mousereach-detect-outcomes` and
`mousereach-grasp-analyze` write their output beside their input unless `-o` names another folder.
Pointed at a filed video's folder (anywhere under the configured Analyzed tree), they rewrote its
filed results in place: no earlier generation kept, no watcher record, no publication lock asked.
Now each refuses before writing anything, with "ERROR: <folder> is inside the filed tree ...
Nothing was written." and exit code 1. To bring filed videos up to date use the watcher's re-run
(`mousereach-version-check --mark`, or change the declared versions on the Watcher Control tab);
to run a step by hand on a copy, point `-o` at a folder outside the filed tree.

`mousereach-backfill-kinematic-versions --apply`, whose job is to correct filed manifests, now
copies each manifest into a dated folder under the pipeline's `_archived` folder before changing it
(`--archive-dir` chooses another place; the folder is printed), replaces it in one step, and leaves
alone any video this machine's watcher database calls crystallized.

Not covered (known leftovers): the review commands and the other backfill commands were not
checked line by line. (`mousereach-assign-reaches` and the triage and advance commands are
covered; see "the other hand step commands refuse the filed tree too" below.)

## one pellet frame and one re-cut rule for the gate, the window and the results step

WHAT WAS WRONG. An answer given before a person's re-cut was kept when its
frames exactly matched a current pellet. The review gate and the review window build a video's
pellets from the segments file, where a pellet ends the frame before the next cut; the results
step (`truth_resolver.resolve_truth_layers`, called by the feature extractor) built them from the
reaches file, where the reach detector ends a segment AT the next cut and adds one more segment
after the last cut (`reach_detector.py`, `reach_detector_v8.py`). On any video a person had re-cut,
the gate saw an exact match on every pellet whose cuts did not move, counted the answer and passed
the video CLEAN; the results step saw no exact match anywhere, voided every earlier answer and
wrote the algorithm's call over the person's, with only a log line. The merged tests missed it
because their reaches file ended the segment the frame before the cut.

WHAT HOLDS NOW.
- **One pellet frame.** `causal_review_io.pellet_span(cuts, i)` -- pellet i+1 runs from cut i to
  the frame before cut i+1 -- is the only definition. `segments_from_segmentation`, `gt_segments`,
  `unified_gt._segments_of` and the review window's pellet list use it. The results step takes its
  pellets from the segments file beside the run (`current_pellets`), with the reach detector's
  reaches attached by number; it falls back to the reaches file's list only when there is no
  segments file (then there are no person's cuts and no re-cut). A segments file a person saved
  whose cuts cannot be read stops the kinematics (no features file) instead of guessing.
- **One re-cut rule.** `causal_review_io.answer_survives_recut`
  decides it for every reader (through `index_review_by_segment`; `hand_scores` calls it directly).
  What the rule says was changed twice since this was written (an unmoved pellet's answer kept,
  then every answer followed by its frames); SUPERSEDED, see "after every re-cut the answers
  follow their frames" below. Saving in the fixer is a re-cut even if no cut moved (the save also
  discards every result built on the old cuts).
- **Never dropped silently.** The gate sends such pellets to triage, flagged
  `answered_before_recut`, as before. The results step now checks the same thing itself
  (`recut_voided_segments` on its own reading of every review copy, less pellets ground truth
  decides): if any is open it raises `feature_extractor.RecutVoidedAnswers` and writes no features
  file. The watcher's kinematics step (`orchestrator._make_features`, both the processing server and
  a node that analyses locally) answers it by flagging those pellets and routing the video to
  triage (`review_gate.route_recut_voided_to_triage`), a hold, not a failure. The step command,
  bring-current and the kinematic backfill treat it like any KinematicsProblem: no features file,
  and the reason printed.
- **Answering again ends the question.** A person who answers a voided pellet again on the new
  cuts often gives the same answer as before. The save does not keep the earlier record's time for an unchanged answer (`stamp_segment_reviewers`): the new answer would still read as given before the re-cut, stay void and be asked again on every pass. The window passes the cuts' time to
  `save_causal_review(cuts_set_at=...)`, and an answer given in the save is never stamped with a
  time before it; an old answer a save only carries along as a record keeps its own time and stays
  void.
- **A reaches file made on other cuts is refused.** The results step checks that each pellet's
  segment in the reaches file starts at the same cut as in the segments file; if not, it writes no
  features file and says to re-run reach detection on the current cuts, instead of putting a
  person's answer on another pellet's reaches (the watcher's gate already holds such a video as
  stale; the step command and the backfill have no gate).
- Ground truth is unchanged: it is matched to the same pellets by frames and put back only where its
  own cuts match (`index_gt_outcomes_by_segment`, `unified_gt`); the review-answer re-cut rule is
  not applied to it.

## an earlier answer on a pellet whose frames did not change is kept

THE RULE. An answer on a pellet whose frames did not change in a re-cut is kept.

SUPERSEDED by "after every re-cut the answers follow their frames" below: an answer on a pellet
whose frames moved is no longer voided; it is placed by its frames or asked again. What follows
is the rule as it was when written.

WHAT HELD THEN. `causal_review_io.answer_survives_recut` (still the one place; every reader --
review window, release check, review gate, results step -- reaches it through
`index_review_by_segment`, and inherits the change):
- an answer given at or after a person's re-cut stands;
- an answer given before it stands only when its pellet's frames (`pellet_span`) are EXACTLY the
  same on the cuts it was given on and on the current cuts. "The cuts it was given on" are the
  cuts the re-cut replaced, which the fixer writes into the segments file as `algo_boundaries`
  (`replaced_cuts`; every current pellet carries them with `cuts_set_at`, `recut_keys`). The
  answer's own frames (`segment_span`) must be a pellet of those cuts and the same frames a pellet
  of the current cuts. Requiring both guards against an old save that stamped the current
  pellet's frames on an old answer while keeping its old time;
- frames moved by even one frame: void, asked again in triage (as before);
- no record of the cuts it was given on (no frames on the answer, no `algo_boundaries`, or frames
  that are no pellet of them): treated as moved -- void and asked again. `recut_verdict` names the
  reason; the log note says it.
- An answer a save kept aside (`unmatched_answers`) is never applied by any reader, so an aside
  answer whose pellet did not move is asked again rather than left to the algorithm's call
  (`recut_voided_segments`).
- The hand-score check's mislabel statements ("this segment is really pellet N",
  `hand_scores.unresolved_mislabels`) are NOT under this rule: any later re-cut settles them, on
  every pellet, because a re-cut can renumber a pellet without moving its frames
  (`causal_review_io.given_before_recut`).
- The save still stamps an answer given in it with the save's time (`stamp_segment_reviewers`,
  time only), so re-giving a voided answer ends the question.

LIMIT. The fixer records only the cuts it loaded. After two re-cuts, an answer given before the
first one is checked against the first re-cut's cuts; its frames are a pellet of those only if
that pellet did not move in the first re-cut either, so it is kept only when unchanged throughout.

Tests: `tests/test_recut_one_span_rule.py` (reaches file written by the reach detector itself), `tests/test_recut_voids_earlier_answers.py`,
`tests/test_recut_voided_pellets_are_asked_again.py` (void and dropped: see "an answer a re-cut voided is dropped, not
asked again").

## a recording PC sends the recordings people have named

WHY. A recording reached the intake (`Unanalyzed/Multi-Animal`) only when a person copied it
there by hand. A person's rename on the recording PC is the check that a recording is what its
name says, and nothing may replace that check; but a recording that was named and never copied
was simply never analyzed, and nothing reported it.

WHAT IS BUILT (`watcher/recording_outbox.py`; operator page `docs/SENDING_RECORDINGS.md`).
- **Off unless configured.** `watcher.recording_outbox` names the folder the recording program
  saves into. Unset = nothing is sent, nothing changes.
- **Every turn of the watcher's loop** (not while it is paused, at most once a minute), before the
  scan: `BaseOrchestrator._maybe_send_recordings` runs one pass of `RecordingSender`. One pass may
  copy for at most `recording_outbox_pass_minutes` (30); the rest waits for the next pass.
  (The watcher's pass is a slice of `recording_outbox_cycle_seconds`, 120;
  `pass_minutes` is the hand-started pass only. See "the recording outbox
  sends in slices".)
- **Only outside recording time** (`recording_days`, `recording_hours`, read fresh each pass). With
  neither set, nothing is ever sent (`send_window_reason`). Recording time and a stop request
  (`watcher_stop.flag`) are checked between every 8 MB block; a copy that is stopped removes its own
  `.partial` and keeps the source. Whether the source changed is checked once the copy is complete.
  While sending is not allowed, what is already known to be held (too small, a duration read on an
  earlier pass, a conflict, repeated failures) is still reported; nothing new is read from a file.
- **Which files.** Top of the folder only, video extensions only. The recording program's own name
  (`YYYY-MM-DD hh-mm-ss`) is never touched ("waiting for a name"). Any other name must pass
  `validator.validate_collage_filename`; one that fails is held with the validator's reason.
- **Never moved:** a file whose size or modified time changed in the last
  `recording_outbox_stable_minutes` (5) of this watcher's looks; a file another program holds open
  (Windows exclusive open, `is_open_for_writing`); the newest video while a program from
  `pause_while_running` is running; a file under `recording_outbox_min_mb` (1), shorter than
  `recording_outbox_min_seconds` (10) or whose duration cannot be read (`probe_duration`: ffprobe,
  else ffmpeg from the PATH or imageio-ffmpeg). The last three are held.
- **Already there?** (How the lookup is done: see "the recording PC never walks the shared drive" below.)
  Before copying, the name is looked up in every place a collage rests on the
  shared drive (`resting_places`: the intake, `Unanalyzed/Unsupported_Tray_Type` and
  `Processing/Quarantine` all the way down, every `Multi-Animal` folder up to four levels under
  `Analyzed` and `Archive`). Same size and SHA-256: only the local file is deleted. Different: held
  as a conflict; nothing is overwritten or deleted, and the conflict is not hashed again until
  either file changes.
- **The copy:** to `<intake>/<name>.partial` (exclusive create; `.partial` is in
  `fsutil.TEMP_SUFFIXES`, so no picker takes it) at low I/O priority (Windows thread background
  mode), source hashed as read, fsync; the source re-checked unchanged; the `.partial` read back
  from the share and hashed; size and hash must match; renamed to the final name without ever
  replacing a file (`_rename_no_overwrite`); the final file's size checked; the source checked
  unchanged once more; THEN the local original is deleted. No `_sent` folder and no waiting period:
  once the verified copy is on the shared drive, the recording does not stay on the recording PC.
- **Failures.** A failed verification removes the bad `.partial`, keeps the source and tries again
  next pass; from `recording_outbox_warn_after_failures` (3) failures in a row it is also held (red).
- **Crash safety.** A `.partial` left by a killed copy is removed once its size is unchanged between
  two passes (so a copy another machine is still writing is never pulled away), then the copy starts
  again. A crash after the rename and before the delete leaves an identical file in the intake; the
  next pass's lookup finds it and deletes only the local copy.
- **Report.** The last pass is kept on the orchestrator and written into every status report
  (`Processing/.node_status/<host>.json`, key `recording_outbox`): sent this pass, the last ten sent,
  held (with reasons), waiting (with reasons), not yet named, named files still on the PC, and why
  nothing is being sent if so. `mousereach-watch-status` prints a summary line per sending node and
  one `[!] HELD` line per held file (red on a terminal that can show color -- on a Windows console
  the command switches on color first, and prints plain text if it cannot --
  `node_status.outbox_lines`); the Pipeline
  Dashboard puts held files in its red attention panel (`node_status.held_recordings`). Every send,
  skip, stopped copy, removed `.partial` and delete is a line in `recording_sends.jsonl` in the
  watcher's log folder; the state between passes is `recording_outbox_state.json` in the processing
  folder.
- **By hand.** `mousereach-send-recordings --preview` lists what a pass would do (copies and deletes
  nothing, any hour); `--once` runs one pass with the same rules, for a PC whose watcher is not
  running.

Tests: `tests/test_recording_outbox.py`.

## a failed recording is a recording issue, set aside before any cut

**Before:** nothing at the intake looked at a multi-animal recording's length or
readability. A recording that stopped after 0.08 s (74 KB, 4 frames) would have
been cut into eight empty single-animal videos that landed in a reviewer's
queue. The recording outbox had its own, separate size and duration minimums
and held such files on the recording PC.

**Now** (`watcher/recording_issue.py`):

* **The check.** Before a GPU node cuts a collage, under the shared crop claim,
  it reads the recording with ffprobe (or ffmpeg alone): readable at all;
  duration at least `recording_min_minutes` (default 5); frames at least
  `recording_min_frames` (default 3000; the container's count, else duration x
  frame rate); at least `recording_min_kb_per_second` (default 5); first frame
  and a frame near the end decode. Three outcomes: ok (cut as usual), issue,
  or could not check (no tool, timeout, file unreachable -- cut as usual with a
  WARNING; an outage is never taken for a failed recording).
  A video stream whose header has no duration (a recording program killed
  part-way) is measured by reading the stream through (ffmpeg -c copy -f null)
  and judged on that length, never called unreadable for the missing header.
* **Set aside.** An issue's reason file
  (`Processing/Review/_Problematic/<collage>.recording_issue.json`: reason,
  what_it_means, measurements, flagged_by, flagged_at, original_path,
  sessions; `what_it_means` and the start of `says` are worded from
  `measurements.case`, and a recording a person set aside that the check
  passed reads `recording set aside`, not `recording failed`) is written
  FIRST, then the collage is moved beside it. A reason file whose collage is
  still in the intake is an interrupted move, finished by the next scan. A
  different file of the same name already in `_Problematic` stops the move
  (nothing renamed, nothing overwritten); the collage is not cut either, and
  its row goes to `failed` with the reason (not `recording_issue`, which with
  no reason file the next scan would read as a release and loop), so it is
  retried up to watcher.max_retries and then listed for a person.
* **State.** The collage row goes to the new terminal state
  `recording_issue` (from discovered, validated, stable, cropping, failed or
  quarantined); the shared claim (`pipeline_collages`) is marked
  `recording_issue`, which, like `cropped`, is never released or taken over.
  Only a person leaves it: collage back in the intake AND reason file gone ->
  `validated`, and the check runs again.
* **Every machine.** A collage's row lives in each GPU node's own watcher.db,
  and the shared database has no row until a node claims it. So the reason
  files are the shared signal: every scan (`FileWatcher.scan` ->
  `WatcherStateManager.apply_recording_issue_marks`) reads them and takes each
  named collage's local row to `recording_issue` before the intake is read. A
  node never logs a crop failure for a collage that was set aside elsewhere,
  and `_process_collage` checks the reason file again under the claim.
* **By hand.** `mousereach-recording-issue FILE --reason TEXT [--by NAME]`
  does the same from any machine (refused when the collage was already cut
  or another machine is cutting it); `--check` runs the check only; `--list`
  lists them.
* **Other cutting paths.** The prep window's crop, `mousereach-crop` and
  `crop_all` refuse a recording issue the same way (they do not move it).
* **Outbox.** `recording_outbox_min_mb` and `recording_outbox_min_seconds`
  are gone. The outbox runs the SAME check with the SAME three settings
  (`OutboxSettings.check`); a failed recording is SENT (it documents what
  happened) and reported under `recording_issues`, not held. Only "the check
  could not run here" is held in red. `_Problematic` is now one of the
  places the outbox looks for an already-sent name, so a set-aside recording
  is not sent again.
* **Shown.** `mousereach-watch-status` (collage count `Recording issue`, and a
  "Set aside as RECORDING ISSUES" section), the Pipeline Dashboard (listed
  under the red panel, not as an alarm), and the census: element
  `recording_issue` (rank above every other) plus a top-level
  `recording_issues` list (collage, reason, flagged_by, flagged_at,
  measurements, sessions). mousedb reads that list; it never imports
  MouseReach. The acknowledgement lives in mousedb (`mousedb missing-videos
  --acknowledge`), which cannot write back here, which is why the dashboard
  does not show these as alarms.

Tests: tests/test_recording_issue.py, tests/test_recording_outbox.py.
Operator guide: docs/RECORDING_ISSUES.md.

## a video cut on a GPU machine with no DLC queue is never stranded

A GPU machine cuts each child of a collage, puts it in its own claim folder on the shared drive
(`Unanalyzed/Single_Animal/.inflight/<machine>/`) and copies it into its local DLC queue. With no
DLC queue configured on that machine, nothing can be posed there. The child's row is not parked `unresolvable` ("no local DLC queue is configured on this node") with a reason nothing ever takes again: with the collage recorded `cropped`, its session would never be posed, even after a person configured the queue.

Instead (`DLCOrchestrator._adopt_single_for_dlc`, `single_claim.NO_DLC_QUEUE_REASON`,
`state.WatcherStateManager._queue_now_configured`):
- the machine's claim on the video goes back to the top of the shared singles folder at once
  (never overwriting a file already there), so any machine with a DLC queue takes it the ordinary
  way;
- the row is parked `unresolvable` with a reason starting "no local DLC queue is configured on this
  node; the video waits in the shared singles folder for any node that has one ...";
- the singles intake takes such a row again on this machine ONCE a DLC queue is configured here
  (while the video is at the top of the folder, stable, and no other machine holds a claim on it).
  It is not taken again while there is still no queue, so the row does not flip on every poll.
  Rows written by older versions carry the same opening words and are taken again the same way.

The collage stays recorded `cropped`: every child of it is in a place a machine can take it from.
For an operator: if a GPU machine's log shows "no local DLC queue is configured on this node", set
the machine's processing folder in `mousereach-setup` (the DLC queue lives inside it) and restart
its watcher; the videos it parked are taken again by themselves. Tests:
`tests/test_cut_child_on_a_node_without_a_queue.py`.

## the collage intake scan asks the share nothing per file

**What was wrong.** Every GPU node scans the shared collage intake folder
(`Unanalyzed/Multi-Animal`) on every poll, and that folder keeps every collage
ever filmed. `WatcherStateManager.discover_new_collages` listed the folder and
then asked the share about each file twice: `Path.is_file()` on the listed
name, then `is_file()` again on the path recorded in the collage's row. So one
scan cost two network round trips per collage, every poll. On a healthy link
that was most of a ~10 s scan. When a node's connection to the share slowed to
seconds per request, the same scan took one to two hours, the node did almost
no posing, and new collages waited hours to be registered.

**What changed.** The folder is read with ONE `os.scandir`, which returns each
entry's file/folder type with the listing (`_scandir_files`), so no further
request is made to learn that an entry is a file. A collage on record whose
recorded path is the path just listed needs no check (`_same_path`, a string
comparison); only a row recorded somewhere else is still checked, as before,
and corrected when that path is not a file. The singles intake
(`discover_new_singles`) reads its folder the same way. Measured against an
intake folder of about 1,800 collages: 3,552 requests per scan before, 1 after.

**What an operator sees.** Nothing changes in what the scan does. The
`Cycle ... scan N s` line in the watcher log is shorter, and it no longer grows
with the number of collages in the intake folder. A scan that is still long
means the connection to the share itself is slow: one plain request is slow
too, for example listing the intake folder in File Explorer from that PC.

Tests: tests/test_discover_collages_no_per_file_requests.py.

## the pick asks the share nothing per claimed or taken video

**What was wrong.** Every pick of every GPU node checks its 'validated' rows
against the places a video is taken from (`_split_gone_singles`). The folders
were listed once, but a row whose video another node had already taken still
pointed into the shared singles folder, and the check asked the share about
that path (`is_file`) anyway. Reading who holds each claim
(`single_claim.inflight_claims`) asked twice more per claimed video
(`is_file`, `stat`) and once per host folder. So on a slow link a pick cost a
round trip per row and per claim, every cycle.

**What changed.** A recorded path inside a folder that was just listed is
answered by that listing. `inflight_claims` reads each claim folder with one
`os.scandir`, which brings each entry's type and modified time with the
listing. Same results, same order. Measured against a live shared folder with
8 taken videos and 11 claims: 52 requests per pick before, 12 after.

**How long a cycle should take, and what to do when it does not.** On a GPU
node a cycle with nothing to pose should take well under a minute, and the
`scan` and `pick` parts of the `Cycle ... s:` line should each take seconds.
If a scan or pick takes minutes, the node's connection to the shared drive is
slow or blocked. That is never normal, and the number of files in the shared
folders does not explain it. Check first that nothing else on that PC works
on the shared drive. A GPU PC's editor workspace, search tool, file indexer,
or a script that lists the shared pipeline tree recursively must not run
against the shared drive: they share the watcher's connection to it, and each
one slowed every request the watcher made. A second program that opens the
shared coordination database (a hand-run copy of the watcher's handlers, for
example) can hold its locks for minutes on a slow connection and block every
node's claims.

Tests: tests/test_split_gone_singles_no_per_row_request.py,
tests/test_inflight_claims_one_listing.py.

## the Run All Steps tab runs the watcher's own steps

**What a person does.** Open the launcher's **Run All Steps** tab on the processing machine, press
**Browse...**, pick the video (the `.mp4`), press **Run All Steps**. The log under the button
shows the watcher's own log lines about that video as it goes; the line above it says how the run
ended:

- **[OK] Passed every check and filed.** -- the video went through every step and is in Analyzed.
- **[HELD] ... It is in the triage / re-segmentation queue** -- a check found a question for a
  person; the video is in that queue now. The line names the Review Queues tab and what takes the
  video back once it is reviewed: the automatic watcher by itself, or a press of **Run the
  pipeline now**, or choosing the video again with **Run chosen videos...**.
- **[HELD] waiting for its hand scores** -- the line says to press Run again once the scores are
  imported (nothing moves the video by itself on a machine with no automatic watcher); or a
  folder in the review queue is in the way (listed under "Folders left for a person" on the Review
  Queues tab). It is not filed until that is resolved.
- **[FAIL] ...** -- a step failed. The line names both ways to run it again: **Run chosen
  videos...** gives a failed video its retries back and runs it at once; **Run the pipeline now**
  retries a failed video by itself one hour after it failed (longer after each later failure),
  up to `watcher.max_retries`.
  (`mousereach-watch-reprocess` gives the retries back without running it.)
- **[NOT RUN] ...** -- nothing was run or moved; the reason says what to do instead.

**What runs.** Exactly what the automatic watcher runs, through its own code
(`watcher/run_one.py` drives `ProcessingOrchestrator._dispatch_work` for that one video): a video
waiting in the posed folder is taken in (registered by the watcher's own scan of that folder if it
is new, then the multi-machine claim, then the copy), then analysed (segmentation, reach detection,
outcome detection, reach assignment), then the quality check, the hand-score comparison, the review
gate and the kinematics, then filed. A video that had failed BEFORE the run is first given its
retries back, once (as `mousereach-watch-reprocess` does); a filed video's re-run that has failed
for good is put back as filed, as the watcher does. A step that fails DURING the run is not run
again by the tab: it shows [FAIL] with the error, and the watcher's own retry rules apply from
there. The watcher state is read again after each step, and the run stops as soon as the video is
filed, held, failed, or did not move on (then the line names the step and what the watcher
record says). The run works on the watcher's own
copy of the video, wherever the file picked in Browse sits. Nothing is pushed into any database.

**What is refused (NOT RUN), and why.**

- A video in the filed tree, or whose watcher state is filed (`archived`, `outdated`): filed means
  done. A filed video is run again with "Re-run video" on the dashboard or the version re-run.
- A video held in a review queue (a live triage or deep-review bundle -- checked by the video's
  name, so a stray copy elsewhere is refused too -- or a state `triage` / `deep_review`) whose
  review is not finished. One whose review is finished is taken back by the watcher's own return
  scan and run (see "run chosen videos takes back one finished review"). The run does not rewrite
  the bundle's algorithm outputs under the reviewer.
- A crystallized video (locked for a publication).
- A video the watcher on this machine has no record of and that is not waiting in the posed folder.
- A video with no pose yet, a quarantined one, or one this machine has no file for.
- On a machine whose role is not the processing machine (this tab runs only there; a graphics-card PC set to analyse does so through its own watcher); when this login cannot name the machine's watcher database, or the file is there but cannot be opened (a database that is named and simply not made yet is made by the run: see "no watcher database yet: settled before anything runs, and every refusal says what to press"); while a watcher runs on the machine (it
  does the video by itself -- use "Put first" on the Run Pipeline tab); while a stop is requested
  (`watcher_stop.flag`) or the watcher is paused.

**Why.** Running by hand must do what the watcher does: one implementation, two ways to start it.
A separate older chain run in the chosen video's own folder would have: no hand-score
comparison, a quality check that let a video through when it could not run, a push of the
kinematics into a database, and no check of where the video was. Picking a filed video's mp4 would rewrite the filed segments, reaches, outcomes and assignment files (and the features file) in
place, with no earlier generation kept and no watcher record.

**Hand-score holds are kept.** The run first reads this machine's list of videos held for their
hand scores (the watcher's restart path, `_restore_score_waits`), so a held video is not analysed
again in full, and the other held videos stay on the machine's list.

## the review-bundle stager goes through the watcher's router

`review/staging.py` (`stage_video`; `python -m mousereach.review.staging --stems ...`) builds a
causal-review bundle by running the four algorithms on a filed video's files. It does not write `<queue>/<video>` itself: the watcher database would never learn the video was held (its record would stay 'archived', or 'crystallized' for a locked video), a crystallized video would get a bundle, and `--overwrite` would regenerate a live bundle in place, under the reviewer.

When the destination is the configured triage or deep-review queue (the default):

- **Refused before anything is written** (the reason is raised and printed as FAILED for that
  video): a live bundle of the video already in that queue, whether or not `--overwrite` is
  given; a video this machine's watcher database does not know; one it is working on or holds
  (any state but 'archived'); a crystallized video; a machine with no readable watcher database.
  Run the stager on the processing machine.
- **Otherwise** the four files are built in a temporary folder (a few hundred KB, removed after)
  and handed to the watcher's router (`review_gate.route_to_queue`): deep review beats triage,
  the hold is recorded in the watcher database ('triage' or 'deep_review'), and the router writes
  the bundle's manifest. The bundle holds no copy of the video or pose; the review tools find
  them where the video is filed. The video then returns from review like any other held video.
- A `--pending-dir` that is not one of the two queues (a scratch folder) is written directly,
  as before; nothing reads it as a queue and the watcher record is left alone.

## the hand crop tools use the claim; prep --archive moves only finished collages; a hand bundle move is all or nothing

**Handing cut videos to the pose step.** The crop tab's checkbox (now "Hand the cut videos to the
pose step", on by default), `mousereach-crop --queue` and `mousereach-prep` (step 2, unless
`--no-queue`) do not copy EVERY mp4 of the output folder straight into this machine's DLC queue with no claim: the watcher would pick the copies up as untracked queue files while the same videos
still waited, unclaimed, in the shared singles folder -- so another machine could claim and pose
them as well (two poses of one video), and a video already posed, filed or held would be queued again.

Each video THIS run cut (nothing else in the folder) is put in the shared singles folder
(`Unanalyzed/Single_Animal`), unclaimed; a video already there is left where it is. A
graphics-card PC's watcher claims each one (the rename into `.inflight/<machine>/`) and poses it --
one machine per video. Nothing is copied straight into a DLC queue. A video whose name is already
in the shared folder, or that a machine already holds for pose, is not handed again; the tab and
the command say how many were "NOT handed on". With no watcher running, press "Run the pipeline
now" on a graphics-card PC's Run Pipeline tab to pose them (`video_prep/core/cropper.py`,
`hand_to_pose`; `copy_to_dlc_queue` keeps its name for scripts and does the same).

What this narrows: the DLC Analysis window (`mousereach-dlc-window`) and `mousereach-dlc-batch` still open this
machine's own DLC queue by default, and the crop tools no longer put anything there. Pointing that
tab at the shared singles folder instead would pose the videos where every machine reads them,
with no claim; use the Run Pipeline tab's pass, which claims each video and poses it in the
machine's own queue. (Those two pose tools still pose whatever is in a folder with no claim and no
watcher record -- a known leftover.)

**`mousereach-prep --archive`** does not move every collage of the folder after cropping whatever its children's state: it applies the watcher's own retirement rule
(`collage_provenance.retire_completed_collages`, which the processing machine runs every few
hours): a collage moves to `Analyzed/Multi-Animal` only when every single-animal video cut from it
is filed with the current versions and has no review pending; the command lists how many were
kept because a child is not done yet, and how many have not been cut.

**Moving a video's files by hand (`mousereach-triage`, `mousereach-advance`).** The bundle move
skipped a file whose name was already taken at the destination and moved the rest, so a video
ended up split between two folders. Now, if any of the video's file names is already taken there,
nothing of that video moves; the command prints "NOT moved" with the names, and the video is not
counted as moved (`segmentation/core/triage.py`, `move_bundle_all_or_nothing`). A move that fails
part-way puts back what it had moved before reporting the error.

## the other hand step commands refuse the filed tree too

`mousereach-assign-reaches`, `mousereach-triage`, `mousereach-advance`,
`mousereach-triage-reaches`, `mousereach-advance-reaches`, `mousereach-triage-outcomes` and
`mousereach-advance-outcomes` now refuse a `-i` folder inside the configured Analyzed tree, before
reading or writing anything, exactly as `mousereach-segment` and the other step commands do: "ERROR: <folder> is inside the filed tree ... Nothing was written." and
exit code 1. Without this check, `mousereach-assign-reaches` would rewrite a filed video's `<video>_reach_assignments.json` in place, and the triage and advance commands would rewrite or move its files.

What the step commands still do NOT do (a known leftover, not a change): run on a folder outside
the filed tree, each runs only its own step, with none of the watcher's checks, review queues or
filing. They are research tools for a copy in a folder of your own. To run the pipeline by hand on
a video with every check, use the Run Pipeline tab ("Run the pipeline now") or the Run All Steps
tab (one chosen video).


## the review gate holds a segment a reviewer said is another pellet

WHY: a person can record that a segment is really another pellet (`true_segment_num` with
`segmentation_wrong`, written by the review tool's old mislabel box; such records are still on
file). The hand-score check refuses to compare such a video and sends it to manual segmentation,
but that check is skipped on a kinematics-only re-run and compares only pellets nobody answered.
The review gate, which every run passes, ignored the statement: a re-run of a reviewed video (the
version scan, a kinematics-only re-run, bring-current) was passed CLEAN and filed again on the cuts
the reviewer had called wrong.

WHAT IS BUILT (`watcher/review_gate.py`, `evaluate_gate` -> `mislabel_on_current_cuts`):
- After the segmentation, staleness and quality checks, the gate reads every mislabel record in
  every copy of the video's review (`hand_scores._review_and_segments`) and decides with the same
  rule as the hand-score check (`hand_scores.unresolved_mislabels`): the record's frames are
  matched to the current cuts; when the current cuts still number that stretch otherwise, the
  video goes to DEEP REVIEW (the re-segmentation queue) with the reason
  "segmentation: a reviewer said segment(s) N show a different pellet, and the current cuts still
  number them otherwise; the cuts must be set or confirmed in manual segmentation".
- The reason names segmentation, so the segmentation fixer lists the video and saving cuts there
  releases it (`release_cli._names_segmentation`). A person's re-cut saved after the record settles
  it (the newest human statement about the cuts wins); an older clear marker does not.
- Easy and Flat trays are never held for it (they are not segmented). A ground-truth file that
  certifies the whole video still passes it CLEAN (checked first, as before).
- A review that cannot be read is logged at WARNING and does not hold the video here.
- Bring-current (`reprocess_video_to_current`, run from Python; there is no `mousereach-bring-current` command) and the "Run Pipeline" tab use the same gate, so they hold such a
  video too.

What an operator sees: the video is in the Re-segmentation queue with that reason. Open it in the
segmentation fixer, set or confirm the cuts and save; the video goes back to the pipeline from
reach detection.

Tests: `tests/test_gate_holds_a_mislabel_the_cuts_contradict.py` (on the commit before this one the
gate returned `clean` for such a video).

## a re-cut by the segmenter voids earlier answers like a person's

The segmenter's re-cut record below still holds; what it does to earlier answers is SUPERSEDED by
"after every re-cut the answers follow their frames" below.

WHY: a re-cut voids every answer given before it, except one on a
pellet whose frames did not change. A person's re-cut in the segment fixer follows it, because
the fixer stamps its save (`corrected_at`, `algo_boundaries`). A triage return whose algorithm
cuts are out of date resumes at segmentation (`resume_point.current_start`) and the SEGMENTER
cuts again; its file recorded no time, so no reader saw a re-cut and earlier answers were fitted
onto the new cuts by frame overlap.

WHAT IS BUILT:
- `segmenter_robust.save_segmentation` reads the segments file it is about to replace (or
  `previous_from`) and writes `causal_review_io.segmenter_recut_record`'s keys into the new file:
  `segmenter_recut_at` (when) and `segmenter_recut_replaced` (the replaced cut frames) when the
  cuts differ; the earlier file's own record unchanged when the cuts are the same; the time alone
  (no record of the old cuts: every earlier answer void and dropped) when the earlier file cannot be
  read; nothing when there was no earlier file.
- `segmentation/core/batch.process_single(previous_cuts=...)` passes an earlier file that is not at
  the output path; `pipeline/reprocess_to_current` (bring-current, which segments into an empty work
  folder) passes the filed copy. The watcher's re-run copies the filed segments file down before
  segmenting, so the segmenter finds it at the output path.
- `causal_review_io.cuts_set_at` / `replaced_cuts` read a person's keys on a person's cuts and the
  segmenter's keys otherwise; `recut_of`, `answer_survives_recut` and every reader (the review
  window, the gate, the release check, the results step) are unchanged and so apply the same rule.
- `hand_scores.unresolved_mislabels` takes only a PERSON's re-cut time
  (`causal_review_io.person_cuts_set_at`) and matches the remaining statements by frames without
  the re-cut keys: a segmenter re-cut neither settles nor voids a "this segment is really pellet
  N" statement.

LEFT AS IT WAS: a segmenter run with no earlier segments file anywhere it can see records no
re-cut (a first segmentation has no earlier answers; a run that does not bring the earlier cuts
along is not detected as a re-cut).

Tests: `tests/test_segmenter_recut_voids_earlier_answers.py` (on the commit before this one a
segmenter re-cut left every earlier answer applied by overlap and the gate passed the video CLEAN).

## no review writer recreates a bundle that left its queue

WHY: while a person has a bundle open, the return scan (or another window's release) can move it
out of the queue; there is no reviewer claim on a bundle. The
Review Queues release button already wrote its clear marker create-only and only into an existing
folder. The review window's Clear button and its clear-on-complete save, the segmentation fixer's
release after a save, and the review save itself wrote through `causal_review_io._write_json`,
which creates missing folders: the bundle came back as a folder holding only a clear marker or
only a review copy, and a marker someone else had written was overwritten.

WHAT IS BUILT:
- `causal_review_io.write_clear_marker_once` is the one clear-marker writer (moved from
  `release_cli._write_marker_once`, which now calls it): create-only (a hard link of a complete
  temporary file), never into a missing folder; False when the folder is gone or a marker exists.
  The Clear button, the clear-on-complete save and the fixer use it and tell the person which of
  the two happened.
- `save_causal_review(create_folder=False)` (the review window passes it whenever it works on a
  queue bundle): when the bundle folder is gone it still writes the durable copy, then raises
  `ReviewFolderGone`, whose message says whether the answers were kept; nothing is written into the
  queue. `_write_json(make_folder=False)` refuses a missing folder instead of creating it.
- The fixer's save refuses, writing nothing, when the bundle folder is gone.

Tests: `tests/test_review_writers_never_recreate_a_moved_bundle.py` (on the commit before this one
the Clear button recreated the folder and overwrote another person's marker).

## a reopened ground truth puts its cuts back by frame

WHY: `unified_gt._overlay_gt_determinations` laid a saved boundary with index k over today's
boundary k by position. With a different number of cuts today, a person's determined cut landed
on another cut's row while the cut really there stayed beside it, and the next save wrote that as
the person's determined segmentation. (Reaches and outcomes were already matched by frames.)

WHAT IS BUILT (`unified_gt.match_saved_boundaries`, `_apply_saved_boundaries`):
1. Each saved cut is paired with the nearest current cut within `BOUNDARY_MATCH_FRAMES` (30, the
   segmenter's merge window), one to one, nearest pairs first, never crossing.
2. Between two cuts paired by frame -- or the start of the list, or its end when the saved file
   holds every cut (indices 0..n-1) -- a remaining saved cut goes on the current cut at the same
   place in that stretch only when the stretch holds the same number of cuts on both sides and the
   placement keeps the cuts in time order. After the last frame-paired cut of a file that holds only
   some cuts ("Save as Ground Truth" keeps only determined ones) the stretch has no end to count
   against; there the row must also be the current cut nearest to the saved cut by frame, and
   the placement must keep time order.
3. A saved cut that is still unpaired is kept, when a person determined it or commented on it, in
   `UnifiedGroundTruth.unmatched_boundaries` (`segmentation.unmatched` in the file; carried through
   both saves, never read as the file's segmentation), logged, and shown by the ground-truth tool
   when the video opens. An undetermined, uncommented one (an older run's guess) is not carried.
The old separate `_seg_ground_truth.json` overlay (`_overlay_old_gt_corrections`) uses the same
matching instead of position.

Tests: `tests/test_gt_reopen_puts_cuts_back_by_frame.py` (on the commit before this one a cut
added or removed today put the person's determined cut on the wrong row).

## posing on a machine's CPUs is removed

`mousereach-cpu-pose` and its module `watcher/cpu_pose_pool.py` are gone, with their tests. Posing
is done only by machines with a graphics card; a processing machine analyses posed videos (and,
where configured, runs the backup sync) and poses nothing. WHY: posing on the CPUs did not work
well enough to keep.

What a machine that ran the pool may still carry, and why each is harmless:
- **A `cpu_pose` section in `~/.mousereach/config.json`.** Nothing reads it; the settings load
  exactly as without it. Delete it when convenient.
- **Claimed videos in `Unanalyzed/Single_Animal/.inflight/<machine>-cpu/`.** The pool's status
  report is no longer written, so such a claim is returned to the shared singles folder by the
  ordinary stopped-holder rule (`single_claim.reclaim_stale`: a holder with no status report is
  judged by the claim's own age, 3 hours). No code that knows about the pool is needed. An empty
  `<machine>-cpu` folder may be deleted.
- **A `Processing/.node_status/<machine>-cpu.json` report.** `mousereach-watch-status` still prints it
  as one line (an old report's "doing" may be a list). Rename or delete it; it never refreshes.
- **The pool's local work folder `<processing root>/CPU_Pose`.** Local copies of videos the pool
  was posing, and their logs. Nothing reads or cleans it any more; once each video's current copy
  is confirmed elsewhere (posed, filed or back in the singles folder), a person may remove it.
- **`cpu_pose_stop.flag` in the processing root.** Nothing reads it; delete it.
- **Videos already posed by the pool.** Untouched. To discard those poses, `mousereach-repose-videos` sends named videos back for a new pose.

For an operator: remove the scheduled task that started the pool, if the machine has one. Where it
lived: `watcher/cpu_pose_pool.py` (deleted). Tests: `tests/test_cpu_pose_pool_removed.py` and
`test_a_removed_cpu_pools_leftover_claim_comes_back` in `tests/test_singles_intake_claim.py`.

## triage bundles are compared again with the hand scores; the lab can suspend the comparison for named sessions

**Triage bundles are compared again with the hand scores
(`review_return.bench_recheck`).** Before: a bundle kept the scores it was
compared with and its "bench disagreement" flags for ever, and the review window
showed those; a bundle leaves triage only once every flag is answered, so an
unanswered bundle whose only disagreements had gone away had no way out. Now the
return scan compares each triage bundle that is there over its hand scores (a
bench flag, or a kept verdict of disagrees / label_mismatch / suspended) with the
scores as they are now, using the pipeline's own check, once per change of the
bundle, its durable review copy or the scores file, and only when no bundle file
changed for 30 minutes (`BENCH_RECHECK_QUIET_S`; the window has no lock, and a
recent file may be a person answering now):

- a label mismatch -> returned through the ordinary return (the review file
  travels with it; no answer is lost); the pipeline's check holds it;
- now agrees (or suspended, or a sheet-error decision), nobody answered
  anything, no other flag open -> returned the same way; the pipeline compares
  again, the gate has nothing to ask, and it is filed;
- otherwise -> refreshed in place: old bench flags taken back, the current
  disagreements flagged, the current scores kept, so the window shows what the
  sheet says now. The review file is never touched.

"Anything else open" is read from the scan's own reading of the bundle (every
kind of question, an uncertain causal reach included), so a bundle held for
another question is never returned only to be sent back. A pellet a person
answered keeps its bench flag everywhere (here and in the pipeline's check): the
flag records why it was asked, and a bundle whose remaining flags are all
answered is then released by the ordinary return.

**The lab can suspend the comparison for named sessions.** The "hand_scores"
section of the lab settings (`mousereach_lab_config.json` on the storage drive)
takes a list `"suspended_sessions"`: `{"video_key", "reason", "set_by",
"set_at"}`. For a session on it the check returns `suspended`: no comparison, no
wait for scores, no bench flags (old ones taken back), no label-mismatch hold;
every other reason to triage (an undecided pellet, the quality check) still
applies. The outcomes file keeps the word and the reason; the review window's
banner says "Bench comparison suspended for this session: <reason>" and its
answer check says why there is no score; `mousereach-watch-status` lists the
suspended sessions. Removing an entry restores the comparison, and the triage
recheck compares the bundle again. WHY in the settings and not in code: which
sessions is a lab fact. The bring-current routine (`reprocess_to_current`)
follows all of this: a label mismatch is not finalized and not routed.

Tests: tests/test_label_mismatch_hold.py,
tests/test_bench_suspension_and_label_decisions.py.

## every filing path asks the watcher's last checks on the features file

The watcher's archive step has refused to file a `<video>_features.json` that still holds a pellet
with no decided outcome ("triaged", "uncertain" or none), or a reach whose extended measures
failed (`_extended_features_error`). The `mousereach-archive` command (on a machine whose watcher
database has no row for the video) and bring-current's finalize would not ask, and could file such a file, so both refuse it, moving nothing: the command says "pellet(s) N in <video>_features.json
have no decided outcome ..." or names the reaches carrying `_extended_features_error`, and exits 1;
bring-current's summary `error` begins "not finalized:" with the same words. The two checks live
in one place, `archive/core.py` (`undecided_pellets_in_features` and `reaches_with_failed_measures`,
which the watcher's own step uses; `filed_features_refusal` for the command and bring-current).

## bring-current files all or nothing, and its holds are visible

Bring-current (`pipeline/reprocess_to_current.py`, run from Python by hand) changed in two ways.

**It files through the watcher's own filing** (`archive/core.archive_video`, the one-step filing
described above under "Filing is one step: the filed folder holds the old results or the new ones, never a mix"), so filing is all
or nothing as far as anyone reading the filed folder can tell. With `finalize=True` and a clean
video:

1. Nothing moves until every check has passed: the gate, this run's features file and its own
   provenance manifest being there ("cannot finalize: this run's provenance manifest was not
   written"), the last checks on the features file (an undecided pellet, failed measures), and
   the video being in the folder the filing rules name ("not finalized: the video is in ..., not
   in ... where the filing rules file it").
2. The filing then copies the new files into the filed folder under temporary names, keeps a
   checksum-verified copy of each file they replace in the versioned Archive, and renames the new
   files into place, the manifest second to last and the features file last. A person's cuts are
   never replaced (refused, nothing moved), and a video with a publication lock record is
   refused. If a rename fails, the previous generation is put back as it was.
3. Files of the previous generation that this run does not replace (an output the current
   algorithms no longer write) are then moved into the Archive too.

The pose copy is not filed (the current pose lives in its own tree), and the Processing index is
not touched (the video was never in Processing).

Bring-current does not archive the old generation first and then move the new files itself in name order (the features file would go first, and a file that failed to move would be left out of the list of moved files with no error: the filed folder could hold new kinematics without the reaches or segments they were computed from, the old ones already archived, reported as success). A filing that fails is the summary's `error` ("not filed: ..."); the filing has put the previous
generation back (when even that fails, the error says so, and a verified copy of the previous
generation is in the Archive). Nothing retries it: fix whatever stopped it and run bring-current
again for the video.

One case is not a failure: every new file was put in place in the filed folder, and only a copy
in bring-current's own work folder could not be removed afterward. The filed folder then holds
the complete new generation. The summary has no `error`; it records the leftover under
`work_copy_left`, the screen says "filed; a copy in its work folder ... could not be removed
afterward ... The filed results are complete.", and the rest of finalize (step 3) goes on. The
work folder is bring-current's own, so nothing needs a person. The summary's `finalized_moved`
then lists every file of this run that is now in the filed folder.

**Every stop is visible.** Whenever bring-current stops a video without filing it or holding it in
a review queue -- for any reason: the pose or a person's file could not be copied into the work
folder, a step or the quality check could not run, the hand-score
comparison could not run, a session whose hand scores cannot be found (hand scores are expected to exist, so this is a defect to fix), any of the checks in step 1, the pose copy could not
be set aside, the filing failed, the review queue could not take a held video ("not held for
review ..."), or a call failed outright ("bring-current stopped: ..."; the error is then raised on to
whoever called bring-current, as before) -- it is:

- in the summary's `error`, as before;
- printed on the screen ("bring-current: <video>: ...", plain ASCII), in a dry run too;
- with `finalize=True`, listed on the Pipeline Dashboard's red panel. The list is
  `<NAS root>/attention/<this machine>_bring_current_held.json`, one item per video, each saying
  what is wrong and what to do. A dry run (`finalize=False`) touches nothing live, so it only
  prints.

The summary also says what was shown (`attention`) and whether it was listed (`listed`). `listed` is true only when the list was really written: with no NAS root set, or a list that cannot be written, `listed` is false and a further printed line says the stop could NOT be put on the list, so that printed line is then the only notice.

Printed but NOT listed. The list is for what a person must fix, and an item stays on it until the
video is filed or held in a review queue, so these are left off it:

- a crystallized (publication-locked) video: nothing to fix, the lock is deliberate (and it is
  never filed, so the item would stay for good). The screen says "Left as it is: the publication
  lock is deliberate ...";
- a video the watcher is working on: nothing to fix, it is the watcher's to finish, and the
  watcher shows its own stops. The screen says "Left to the watcher, which is working on it.";
- a machine with no watcher database: nothing is wrong with the video; the screen says to run
  bring-current for it on the machine whose watcher database holds it (the processing server);
- older files that could not be moved into the Archive after the new generation was filed: no
  later filing would clear the item (bring-current skips a video whose filed results are
  current), so the screen says to move them by hand into the versioned Archive.

A listed item goes away by itself when the video is filed (by bring-current or by the watcher), or
when bring-current holds it in a review queue, where a person sees it.

## bring-current names a failed copy of the pose's frame-rate record

Bring-current copies the pose's frame-rate record (`<pose>_meta.pickle`, written by DeepLabCut)
into its work folder with the pose, so the kinematics can turn frames into seconds even when no
video file is found. A failed copy is not ignored (the kinematics would refuse for "no frame rate" and a person would go looking for a missing record). It is not a refusal on its own (the
video file, when found, gives the frame rate too), but the summary records it under
`pose_record`, and when the kinematics could not be made the reason names it: "cannot finalize:
no kinematics were made for this run (the pose's frame-rate record ... could not be copied into
the work folder)".

## mousereach-backfill-manifest-versions asks the publication lock

`mousereach-backfill-manifest-versions --apply` rewrites filed processing manifests (a copy of
each is kept first). It asked no publication lock at all, so a crystallized (publication-locked)
video's filed record was rewritten. It now asks exactly as `mousereach-backfill-kinematic-versions
--apply` does: a video is left alone ("crystallized -- left alone" in the counts) when this
machine's watcher database or the lock record beside its filed results
(`<video>_crystallized.json`) says it is locked, or when the lock record cannot be checked; and a
login that cannot name its watcher database is refused before anything changes ("[FAIL] ...; no
manifest was changed", exit code 1). Without `--apply` it only reports, as before.

## mousereach-resolve-triage-from-gt refuses the filed tree too

`mousereach-resolve-triage-from-gt -i <folder>` copies answers from ground-truth files into the
outcomes and reaches files of every video in the folder, rewriting them in place. Pointed at a
filed folder it changed filed results with no earlier generation kept. It now refuses a folder
inside the configured Analyzed tree before reading or writing anything, with the same message
and exit code 1 as every other hand step command.

Every hand step command now calls the same guard (`pipeline/analyzed_tree.refuse_filed_output`):
`mousereach-segment`, `mousereach-detect-reaches`, `mousereach-detect-outcomes`,
`mousereach-grasp-analyze`, `mousereach-assign-reaches`, `mousereach-resolve-triage-from-gt`, and
the triage and advance commands of segmentation, reaches and outcomes. (`mousereach-reject-tray`
is retired and moves nothing; the Run All Steps tab runs the watcher's own steps and refuses a
filed video itself.) None of them has an option to write into the filed tree anyway: one step's
new output beside the older outputs of the later steps would no longer be one run's results.
Filed videos are brought up to date by the watcher's re-run (`mousereach-version-check --mark`).

## the quarantine purge never deletes a collage

Why quarantine exists: it is the watcher's name gate. A file whose name cannot be read is
moved to `Processing\Quarantine` with a `.quarantine.json` note, by the collage intake, the
single intake and the posed-folder intake (`watcher/state.py`, `validator.quarantine_file`),
and is never processed until a person releases it under a readable name.

`mousereach-watch-quarantine --purge` does not delete every file in that folder for good after one y/N question (a misnamed multi-animal recording is the only copy of that tray's recording, and each file's 'quarantined' row would be left behind). It follows one rule
(`watcher/quarantine_purge.py`):

* A multi-animal recording (collage) is the irreplaceable source and is NEVER deleted. A file
  the purge cannot prove to be a single (several animals in its name, a name it cannot read, a
  non-video file, or a "single" at least half the size of its collage) is kept like a collage.
* A single-animal video is deleted only when the collage it was cut from is found: same date,
  same tray letter and run, the single's animal among its eight, in `Unanalyzed\Multi-Animal`,
  in a `Multi-Animal` folder inside `Analyzed` or `Archive` (at most six levels down), or at the
  path a watcher-database collage row records, when that path is under the pipeline root. A
  collage in quarantine does not count; a backup location is never read and does not count. Bytes never decide: two cuts of one collage
  differ byte for byte.
* A crystallized video is never touched.
* `--purge` alone is a dry run (lists "Would delete" with each collage relied on, and "Kept"
  with each reason). `--purge --delete` asks for a typed "y", works the list out again, and
  checks each file once more before deleting it.
* A deletion first takes away the 'quarantined' rows in the shared `watcher_central.db`
  (`PipelineCoordinator.retire_quarantined_video`) and in this machine's database
  (`WatcherDB.retire_quarantined_video`, with a `quarantine_purge` processing-log line), then
  appends a line to `<nas_root>\watcher_logs\quarantine_purge.jsonl` (file, size, SHA-256,
  collage relied on), then deletes the file and its note. If a row or the log cannot be written,
  the file is kept. A row in any other state belongs to a live video of the same name and is
  left alone. Only the row on the machine running the purge (and the shared rows) goes; a row on
  another node stays until a purge runs there.

## the recording PC never walks the shared drive

**Before:** every pass of the recording outbox, preview included, looked a name up by walking the
shared drive from the recording PC (`recording_outbox.build_index` -> `resting_places`): `os.walk`
all the way down `Unanalyzed/Unsupported_Tray_Type`, `Processing/Quarantine` and
`Processing/Review/_Problematic`, and a four-level listing of `Analyzed` and `Archive` looking for
`Multi-Animal` folders -- hundreds of network folder listings per pass. A long recursive walk of the
share from a PC is what must never happen: when that PC's connection to the share degrades, each
listing takes minutes, the watcher crawls, and `watcher_central.db` (on the same share) waits behind
it for every machine. Rule: a graphics-card or recording PC never walks the shared drive.

**Now** (`watcher/collage_index.py`, `watcher/recording_outbox.py`):

* **The processing server writes one file.** `ProcessingOrchestrator._scan_phase`, step
  `scan/collage index`, only when `watcher.mode` is `processing_server`, at most every 10 minutes,
  on its own thread (`collage_index.Rebuilder`, `REBUILD_EVERY_S`; one build at a time): `resting_places` (moved here unchanged) is walked
  and every file directly in each resting place is written to
  `<nas_root>/Processing/.collage_index.json` -- `{format, built_at, built_at_epoch, built_by,
  seconds_to_build, entries: {lower-case name: [{path: relative to nas_root with forward slashes,
  bytes}]}}` -- through `write_json_atomic` (a reader sees the old file or the new one).
  `built_at` is the time the walk STARTED. A failure is a WARNING and the previous file stays. By
  hand: `python -m mousereach.watcher.collage_index`.
* **The recording PC reads that one file once per pass** (`collage_index.read`, never raises; status
  `ok`, `missing` or `unreadable`, reported as `recording_outbox.collage_index` in the node status)
  and stats single named paths (`_named_file_exists`, `RecordingSender._whereabouts`):
  `<intake>/<name>`, `Processing/Review/_Problematic/<name>` (`set_aside` puts a recording there
  flat, by name), and every path the index lists for the name (a listed path with a drive, a leading
  slash or `..` is ignored). No folder on the share is listed.
* **The index is a pointer, never proof.** The found files go to `_match_existing` unchanged: the
  same size and SHA-256 (the copy on the share opened by name and read in full) -> only the local
  copy is deleted; different -> held as a conflict.
* **Sent before, moved since: wait, never resend, never delete** (`_unlocated`). (a) The index lists
  a path that is not there now, or (b) nothing is found and the shared claim table already has a row
  for the name (`claim_lookup` -> `PipelineCoordinator.get_collage_claim`: ONE row, asked only when
  nothing was found by name; the watcher uses its orchestrator's coordinator,
  `mousereach-send-recordings` builds one on first use). The file waits; once an index built after
  it was first noticed (`state.unlocated`) still does not show it, it is held in red for a person.
  WHY not send: a second copy of a collage that was already cut would be cut again. WHY not delete:
  nothing confirmed a copy.
* **Sent only on an answer.** A name found nowhere is sent only when at least one source ANSWERED
  "not known": the claim table returned no row, or the index was read (`ok`) and does not list it.
  Then it goes as before (copy to `.partial`, read back from the share, SHA-256 compared, rename
  without overwrite, THEN the local delete). With the index `missing`/`unreadable` AND the claim
  table not answering (lookup raised, or the watcher has no coordinator -- the orchestrator's
  lookup raises then, so "no coordinator" is never read as "no row"), it is not sent: `_fail`
  counts it, red from `recording_outbox_warn_after_failures` passes. WHY: those are the degraded-
  share conditions; sending then could copy an already-filed collage back into the intake.
  `summary_line` adds "the server's collage index is missing/unreadable" when it is.
  * **Why not the coordination database alone:** `pipeline_collages` has a row only once a machine has
  claimed a collage for cutting, and holds no path and no hash; where a filed collage went is kept
  only in the filing machine's local database. It can say "known", not "here, with this content".
* **Unchanged:** a local original is deleted only after the copy on the share is verified by
  SHA-256 read back from the share; same name with different content is held, never overwritten;
  nothing is sent inside `recording_days`/`recording_hours`.

Tests: `tests/test_recording_outbox.py`. `test_a_pass_never_lists_a_folder_on_the_shared_drive`
and `test_a_preview_never_lists_a_folder_on_the_shared_drive` patch `os.walk`, `os.scandir`,
`os.listdir`, `glob.glob`/`iglob` and `Path.iterdir`/`glob`/`rglob` and count every call on the fake
share; the index, the pointer-not-proof rules, the wait and held rules, the missing-index send and
the server-only build and the send-only-on-an-answer rule each have their own test. The two no-listing tests fail if the sender walks the share.

## a shared-drive outage is a pause; the watcher waits and resumes on its own

**For the person running the lab:** if the shared drive drops, the watchers wait and resume on their
own. Nobody needs to stop, restart or remap anything. `mousereach-watch-status` shows such a node as
`waiting  shared drive unavailable since <time> -- waiting (...)` whenever the drive can be written
at all, and the node's log says it once when the drive goes, once an hour while it stays away, and
once when it is back. A stop flag (`watcher_stop.flag`) still works during the outage.

Without these rules, when the shared drive goes away for a while, every graphics-card node's watcher would sit for hours inside shared-drive calls with no time limit (the scan, the work-order file, the
version declaration, staging, the shared record) and never come round to read its stop flag; one node would read the version declaration as "not there" and log "No DLC shuffle specified ... DLC is
stopped on this node", treating a passing outage as a setting to fix; and the processing machine's
watcher, restarted during the outage, would crash at startup (`WinError 64` out of the first look at the
drive) and stay down after the drive came back.

What holds (`src/mousereach/shared_drive.py`, used by the watcher):

* **One question at the top of every cycle.** "Is the pipeline folder a folder?" -- one `os.stat`,
  asked in a worker thread with a 20 s limit (`ShareMonitor`, `probe`), so the question itself
  cannot hang. While the answer is no, that turn does NO shared-drive work: no scan, no pick, no
  claim, no sending recordings, no pause upkeep. Claims and local files are kept as they are. The
  stop flag is read before the question, every turn. When the drive answers again the next turn
  works as usual. "No" means: an error Windows gives for a network location that is away (53, 59,
  64, 67, 121, 1201, 1222, 1231, 1232, 2250), a drive letter that is not there, or no answer in
  time. A drive that answers but has no such folder also waits mid-run, and then nothing is written
  there, not even the status report, so the folder is never re-created by accident.
* **Small shared reads have a time limit and keep the last good value.** The version declaration
  (`pipeline/versions.get_current_versions`) and the work-order file
  (`watcher/work_priority.read_lab_priority`) are read with a time limit (`read_text_bounded`,
  30 s). A drive that is away is never read as "no file". The declaration falls back to the copy
  this machine last read (in memory, and in `pipeline_versions.last_good.json` in the machine's own
  processing folder, so it survives a restart during an outage); the work order keeps the order in
  use. `resolve_dlc_shuffle` raises `SharedDriveUnavailable` -- a wait -- instead of the "no
  shuffle" setting error when the declaration cannot be read and there is no earlier copy.
* **One stuck call per purpose, never a pile.** A call that does not answer in time is abandoned,
  not killed (Windows cannot cancel a pending network call). While it is still stuck, the next call
  for the same purpose is refused at once (`call_bounded`), so a dead drive costs one waiting thread
  per purpose, not one per cycle. The node's status report is written the same way (15 s).
* **No video is marked failed or unresolvable for an outage.** The watcher's database refuses a
  failed mark (videos and collages) and an unresolvable mark while the drive does not answer, or
  when the error carries one of the codes above (`WatcherDB.failure_guard`, set by the watcher;
  other tools are unaffected). The work item is put back the way startup recovery puts back a
  stopped watcher's work: a pose in hand to the pose queue, a crop to `stable`, a filing to
  `processed`; any other state is already one the loop picks up again. No retry is spent. The log
  says "interrupted by the shared drive being unavailable ...; left as '<state>', not failed".
* **The stop flag works even while a call hangs.** The drive can die in the middle of a cycle, after
  the question was answered. A watchdog thread (`StopWatchdog`) ends the watcher when ALL of these
  hold: the stop flag is there; the loop has not come round for 10 minutes; no pose is running (a
  pose is local GPU work and is left to finish for up to 45 minutes); and the drive does not answer
  right now. It logs why and exits with code 0, leaving the flag in place. Safe because the local
  database survives a process exit, files written to the drive go through a temporary name first,
  and startup recovery puts back what was in hand.
* **Startup waits instead of crashing.** `mousereach-watch` (not `--dry-run`) first waits for the
  drive: it says once on screen that it is waiting and how to stop waiting, then asks again after
  15 s, 30 s, 60 s ... up to every 5 minutes, reading the stop flag every few seconds. A drive that
  answers but has no such folder is a setting and is still refused, as before. `check_nas_root` no
  longer raises on a network error.
* **A vanished drive letter is mapped again.** When the letter is not mapped at all (and no local
  disk is under it), the watcher maps it again with `net use <letter> <share> /persistent:yes` (no
  password: the logged-on user's own access, no prompt), at most every 10 minutes, and only to a
  share that answers. The share is the one this machine noted while the drive worked
  (`shared_drive_origin.json` in its processing folder) or Windows' remembered mapping. WHY the
  letter and not the network path: every recorded path (database rows, claim markers, queue copies,
  folders derived from `nas_root`) uses the letter, and several checks compare paths as text;
  working on the network path would give one file two names mid-run. A letter that is mapped but not
  answering is left to Windows' own reconnect, because deleting a wedged mapping is itself what hung
  for half an hour. (`Paths.NAS_ROOT_ORIGIN` only says where `nas_root` came from -- 'config' or
  'unset' -- it is not a network path, so there was nothing there to reuse.)
* **Status.** A new node state, `waiting for shared drive` (`node_status.WAITING_FOR_SHARE`), with
  the reason. It is written when it can be: an outage seen by one machine alone (its own connection
  wedged) leaves the drive readable for the rest.

What this does NOT do: a call already in flight when the drive drops cannot be interrupted; the loop
waits for Windows to give up on it (or the watchdog ends the process on a stop request). A node whose
status report stays unwritten for 3 hours can lose its posed-video claims to another node, exactly
as before (the claim rules are unchanged).

Tests: `tests/test_shared_drive_outage.py` -- a dead share stood in by `os.stat` / `os.listdir` /
`os.scandir` that hang or raise WinError 64/121 for paths on it: a cycle returns within the time
limit and starts no scan; the stop flag is honored during an outage, and the watchdog ends a watcher
stuck in a call; work resumes when the share returns, with one "unavailable" line and one "back"
line; no failed or unresolvable mark is written (an error out of a handler, and a handler that marks
failed itself) while a real failure with the drive up is still recorded; DLC keeps its model from
the last copy, and with none waits instead of the setting error; startup waits, stops waiting on the
flag, and still refuses a missing folder. Run against the previous code with only the new module
added: 12 fail and 5 error (all of the above); the 16 tests of the module's own pieces pass.

## the recording outbox's already-sent delete records the hash it compared

When a named recording is found on the shared drive with the same size and SHA-256
(`RecordingSender._match_existing` -> `_already_there`), only the local copy is deleted. The
`deleted_local_already_on_share` line in `recording_sends.jsonl` now carries `sha256`: the hash
both copies were found to have (before, it held only the place and the size, so the record of a
delete could not show what it was based on). `sent` lines already carried it.

Tests: `test_already_on_share_delete_logs_the_compared_sha256`.

## the recording outbox sends in slices, so it never starves posing

WHY. The send step runs at
the start of EVERY watcher cycle (`_maybe_send_recordings`, before the scan and the work item), and a pass that ran up to its 30-minute cap (`recording_outbox_pass_minutes`) would leave the cycle one work item, so the PC's graphics card would pose about one video per 30-45 minutes instead of about four an hour. A deadline checked only right before a copy, AFTER the per-file recording check, would also let ffmpeg run on every remaining file once it passed.

WHAT IS BUILT (`watcher/recording_outbox.py`, `RecordingSender.run_pass(preview, budget_seconds)`).
- **A slice per cycle.** The watcher calls `run_pass(budget_seconds=settings.cycle_seconds)`; new
  setting `watcher.recording_outbox_cycle_seconds`, default 120, at least 10
  (`OutboxSettings.cycle_seconds`). A hand-started pass (`mousereach-send-recordings --once`)
  passes no budget and uses `recording_outbox_pass_minutes` (30), its only remaining use.
  `_OUTBOX_MIN_INTERVAL_S` (60 s between looks) is unchanged.
- **The limit is checked before a file is begun, and once reached nothing more starts.** The check
  sits right after the local stat and the unchanged-time bookkeeping (`_stable`) and BEFORE the
  open test, the conflict stat on the share, the recording check (`_verdict` -> ffmpeg), the
  lookups and every SHA-256. A recording-time start or a stop request seen there stops the pass the
  same way. Files not reached are reported from what is already known only (`_known_hold(...,
  look_at_share=False)`: a remembered conflict while the local file is unchanged, a remembered
  "cannot check", repeated failures) or as waiting ("not reached in this pass's 120 s; sent on a
  later pass"). The local stat and `_stable` still run for them so the unchanged-for-5-minutes clock
  keeps running and `on_this_pc` stays exact.
- **A begun file is finished** (lookup, hash, copy, read-back, rename, delete), so a slice can run
  over by one file's work. WHY: stopping mid-copy throws the copy away, and a file whose copy takes
  longer than the slice would then never be sent. Recording time and the stop flag still stop a copy
  between 8 MB blocks, as before.
- **Next slice carries on where this one stopped.** The first file not reached is saved as
  `resume_at` in `recording_outbox_state.json`; the next sending pass goes round the folder from it
  (`_in_turn`). A pass that reaches every file clears it (next pass starts from the oldest). WHY: in a
  fixed oldest-first order a file that is slow or fails every time would be begun first in every
  slice and the rest never reached.
- **Unchanged:** a local delete only after size + SHA-256 of the copy read back from (or already on)
  the share match; never an overwrite; nothing sent inside `recording_days`/`recording_hours`; the
  index-and-named-paths lookup with no listing of the share; no outbox work in a turn where theshared drive does not answer.

Tests (`tests/test_recording_outbox.py`):
`test_a_watcher_slice_stops_at_its_budget_with_a_large_backlog` (12 files, 50 s of recording
check each, 120 s: 3 begun and sent, the clock does not run past one file's overrun),
`test_no_recording_check_and_no_hashing_after_the_deadline`,
`test_the_next_slice_carries_on_where_the_last_one_stopped` (a file that fails after a whole
budget every time no longer blocks the rest), `test_the_watcher_turn_uses_the_cycle_budget_not_the_pass_cap`,
`test_work_items_run_between_send_slices` (the real watcher loop: never more than one slice of
sends before a work item), `test_cycle_budget_config_key_and_default`; plus
`test_a_held_conflict_stays_red_in_a_pass_that_ran_out_of_time`.

---

## filed is final

**The rule.** Once a video is filed, what the four algorithms decided
for it -- its cuts, its reaches, its pellet outcomes and which reach caused each one -- is its
final answer for good. A newer segmenter, reach detector, outcome detector, reach assignment or
pose model applies only to videos that are not filed yet. Only the kinematics (pure measurement on
settled frames) may be recalculated on a filed video, and a kinematics recalculation never holds
the video and never asks a person anything. Nothing automatic ever takes a filed video back into a
queue; a person may, and then the filed copy stays in Analyzed until the new run is filed and
replaces it. WHY: people are only shown what the algorithms could not decide, and their answers are
anchored in the frames of a video that does not change; re-running the algorithms on a filed video
can only contradict settled answers.

What this changes, place by place:

- **The version scan** (`watcher/reprocessor.py`, `filed_is_final`). For a filed ('archived')
  video only a newer kinematic extractor, a person's review or ground truth its kinematics have not
  applied yet, or a missing session file (Easy/Flat) can mark it 'outdated' -- always with scope
  'kinematics'. A newer algorithm or pose model never marks it; the scan counts such videos under
  `filed_final_kept` and names them with the components a newer declaration would have re-run
  (`filed_final_kept_videos`). Before, the scan marked them from the earliest stale stage ('full'
  for a new pose model). Easy/Flat videos filed without their session file get it from the
  kinematics step alone, from their filed reaches (before: re-run from segmentation).
- **'outdated' rows the scan marked earlier** for an algorithm stage (no `mark_reason`): narrowed
  to 'kinematics' while kinematics are still owed, otherwise put back to 'archived'
  (`narrowed_to_kinematics` in the summary). A row a PERSON marked (dashboard Re-run,
  `mousereach-repose-videos`, which always carry a `mark_reason`) is never changed.
- **A filed video's kinematics-only re-run** (orchestrator `_filed_kinematics_only_run`,
  `_filed_kinematics_refusal`): no quality triage, no hand-score comparison and NO review gate (a gate that ran could hold a filed video for a segment nobody had answered). It recomputes
  no algorithm: if a filed output it measures (cuts, reaches, Pillar outcomes) is missing, or the
  pose is unusable, the re-run is not done -- the row goes back to 'archived' with the reason in its
  error message and on the machine's failed re-runs attention list
  (`_restore_filed_after_failed_rerun`), and the filed results stand. If the extractor refuses (the filed decisions would change, a person's re-cut voided
  an answer, an answer could not be applied), the same: given up, filed results stand -- never held,
  never routed to triage, never retried into the same refusal.
- **The re-pose round trip** (`watcher/repose.py`, `adopt_staged_reposes`): a declared-model pose
  that turns up for an 'archived' row is never adopted (before: the filed video was re-run from
  segmentation on it automatically). A filed video is re-posed only on a person's command
  (`mousereach-repose-videos`, which parks the row 'outdated' / 'full' first).
- **`mousereach-route-to-queue`** (a person's command) puts a COPY of the filed folder into the queue
  (`watcher/filed_copy_route.py`): the files are copied, checksum-verified, into
  `<queue>/.filed_copies/<video>/` and that copy is routed by the ordinary router, all or nothing.
  The filed folder is not moved, renamed or written. Before: the filed files were moved into the
  queue, so the video had no filed result until it was filed again.
- **The mislabel divert** (version scan): fires only on a review a PERSON saved on the filed video
  saying a segment shows another pellet, and now also routes a copy; the filed results stay.
- **Bring-current** (`pipeline/reprocess_to_current.py`): finalize refuses a filed video
  (`FILED_IS_FINAL_SAYS`); run without finalize to evaluate a new version (everything stays in the
  work folder). The review-bundle stager, a person's tool, is not affected.
- **Evaluation**: the version simulator (`eval/version_simulator.py`) evaluates from a temporary
  folder of its own; before, it renamed its simulated reaches file over `<video>_reaches.json` in
  the folder it was evaluating and wrote the original back afterwards. The other evaluation
  commands (`mousereach-eval`, `-eval-direct`, `-algo-vs-human`, `-update-algo-ref`,
  `-perf-eval`) read algorithm outputs and write only reports, never into Analyzed.

Not changed: `mousereach-repose-videos` still moves the distrusted pose and the outputs made from it
out of the filed folder into `Analyzed/Archive/<label>/` before the request is written. WHY: that
pose carries the declared model's name, and the round trip treats a declared-model pose in the
filed folder as "already satisfied" -- left there, it would re-run on the very pose the person
distrusts. Keeping the filed results in place for it needs a way to mark a pose as distrusted;
until then this command is the one person-prescribed path that takes the filed copy away.

Tests: `tests/test_filed_is_final.py`; tests were changed to the rule: test_filed_rerun_skips_checks, test_version_scan_start_stage,
test_easy_flat_session_only, test_repose, test_reprocessor_archive_skip, test_version_scan_cache_on_disk,
test_watcher_integration (TestDLCStaleScope), test_recut_voided_pellets_are_asked_again,
test_route_cli_db, test_route_recheck_answered, test_unpicked_outcome_is_not_an_answer,
test_unfinished_routes_are_finished, test_kinematics_only_rerun_keeps_filed_decisions,
test_bring_current_keeps_the_watchers_rules.

## session flags are only recorded

**Session flags are only recorded.** A session
flag holds nothing and changes nothing; it is only recorded where it can be found later.

- **The review window's Flag Session** (`review/causal_review_widget._flag_session`, button "Flag
  Session (note)") records who, when and why (the notes box) in the review root's
  `flagged_sessions.json`, saves the review, and stops there. It does not move the video on screen to the re-segmentation queue. Records do not carry `requires_human_review` -- nothing requires anything.
- **The features file carries it.** Every features file the kinematics step writes (Pillar and
  Easy/Flat, `orchestrator.with_session_flag`) has a `session_flag` key: the flag record of its
  mouse+day session (`session_key`: `<date>_<animal>`), or null. Read fresh from
  `<NAS>/Processing/Review/flagged_sessions.json` each time.
- **Filed videos get it too.** The version scan marks a filed video for a kinematics-only re-run
  when its session was flagged after its features file was written (stale component
  `session_flag`; `ReprocessingScanner._pending_session_flag`, comparing the flag's `flagged_at`
  with the features file's modified time). Kinematics are the one thing a filed video may have
  recalculated, so this never re-runs an algorithm or asks anyone anything.
- **For a database integrator:** export `session_flag.flagged_by`, `.flagged_at` and `.reason` as a
  marker column per row; nothing should be left out or treated differently because of it.

Tests: `tests/test_session_flag_is_only_a_note.py` (includes a "flag already carried, nothing owed" control). Tests of the old move were changed to "moves nothing":
test_browse_after_bundle, test_escalate_records_deep_review, test_move_buttons_stop_when_save_fails,
test_queue_moves_take_the_bundle_claim, test_queue_move_reports_unrecorded_state,
test_route_onto_itself_moves_nothing; test_flag_session_voids_old_deep_review_clear.py is removed
(the button no longer touches the clear marker).

## a finding no person can fix starts the video over from a new cut

**A finding no person can fix starts the video over from a new cut.** Two kinds of critical quality finding are not questions anyone can answer in a review window, so they do not hold a video for a person:

1. **the pose cannot be used** -- it will not load, or points every tray needs (SABL/SABR among
   them) are missing (`pipeline/pose_check.py` before segmentation, or the quality triage's
   POSE_UNUSABLE findings);
2. **a step's output is missing or cannot be read** (the quality triage's "Missing <step> file" /
   "Could not read segments file").

For either, a video that is **not filed** is started completely over
(`watcher/restart_from_recrop.py`, `ProcessingOrchestrator._restart_from_recrop`):

- its single-animal video is **cut again** out of its multi-animal recording (the same ffmpeg crop
  the graphics-card PCs use; the position is the animal's place in the recording's name);
- everything MouseReach made for the failed attempt -- the old single, its pose, every step output,
  in this server's processing folder and in the shared posed folder -- is **deleted** (not archived:
  "no garbage sits around gathering dust"). **Never** deleted: the multi-animal recording, and
  anything a person made (a review, ground truth, hand-set cuts, a clear marker, or a step file a
  review tool wrote a person's mark into; `review_routing.is_person_file` decides, and a file that
  cannot be read counts as a person's);
- the new cut goes into the processing folder and to `<NAS>/Processing/Repose_Queue/_parked/<video>/`,
  a pose request naming it goes into the shared Repose_Queue, and the row is parked
  `outdated` / scope `full` with `mark_reason` "restart from re-crop: <error>". The existing
  re-pose round trip then takes over: a graphics-card PC poses it, the server adopts the pose and
  runs every step after posing;
- every restart is one line in `<NAS>/Processing/Restarts/<video>.json` (time, machine, error,
  outcome).

**Restarts are unlimited, except** (each listed red on `<NAS>/attention/<host>_restart_stopped.json`
and the row marked failed with no retries left, so the failed-video retry does not walk into it
again):
- the **same error has ended 5 restarts in a row** (numbers and paths do not make errors different):
  restarting stops -- a person must find why;
- the **multi-animal recording cannot be read** (the cut fails): a recording problem, at once;
- the **multi-animal recording cannot be found** (Unanalyzed/Multi-Animal, any Multi-Animal folder
  in Analyzed or Archive, the watcher database's collage rows): recordings are never deleted, so a
  person must find it.

An empty box in a recording (a blank position) is intentional: it has no single at all and is never
a problem. **Unchanged:** an unexpected boundary count and an uncertain or low-confidence outcome are
questions a person answers -- they hold the video in review exactly as before. A FILED video is
never started over automatically (filed is final); its own-model unusable pose goes on as before,
and an old-model one goes through the re-pose round trip as before.

**What an operator sees:** a restarted video shows as `outdated` with the reason above in
`mousereach-watch-status`; a stopped one as `failed` with the red-panel line saying which of the
three it was and what to do.

Videos already held in a review queue for one of these two findings are not started over by themselves -- they reach the watcher again only when a person clears them.

Tests: `tests/test_restart_from_recrop.py` (a new module);
`tests/test_unusable_pose_is_never_sent_to_review.py` (the two not-filed cases now start over).

## triage release reads ground truth inside the bundle

WHY: an answer a person gives about the correct pellet or segment is taken as true. The release check (`triage_status.triage_status`) read ground truth only
through the corpus index, which covers the machine's processing folder, not the shared review
queues. A triage bundle carrying the ground-truth tool's `<video>_unified_ground_truth.json` that
answered every flagged pellet therefore counted as open, while the review window hid it because it
had ground truth: never shown, never released.

WHAT IS BUILT:
- `triage_status.triage_status` passes `extra_dirs=(directory,)` to `gt_resolved_segments`, the
  reading the gate already used: ground truth in the bundle first, then the index. A bundle whose
  flagged pellets are all answered (by a saved review, by ground truth, or both) is released by the
  return scan on its next pass, re-enters the pipeline and is filed like any answered bundle.
- "About the correct pellet": a ground-truth outcome counts for the current pellet its frames match
  in the ground truth's OWN cuts (`index_gt_outcomes_by_segment` -> `index_review_by_segment`, the
  matching every review answer goes through). When a re-cut set the current cuts, the re-cut rule
  applies (`answer_survives_recut`): ground truth determined before the re-cut stands only where the
  pellet's frames are unchanged; that pellet is otherwise asked again. Each ground-truth outcome now
  carries its `determined_at` (or the file's `last_modified_at`) into that test, so ground truth
  made AFTER a re-cut is an answer about the current cuts and stands (before, with no time, it was
  always treated as given before the re-cut).
- Review window (`causal_review_widget._bundle_needs_review`): a triage bundle with ground truth is
  hidden only when ground truth and saved answers leave no flagged pellet open (the scan releases
  it); otherwise it is shown and the walk skips every pellet ground truth answered
  (`ground_truth_answered`).
- `review_return._note_gt_not_counted` no longer lists anything (the stuck case it listed is now
  released); it only takes off a listing older code wrote.

DATA: on deploy the first return scans release every triage bundle whose in-bundle ground truth
answers all its flagged pellets (subject to the scan's usual per-scan limit and its hand-score
re-check).

Tests: `tests/test_triage_release_reads_ground_truth_in_bundle.py` (5 of 6 fail on the commit
before); `tests/test_triage_bundle_held_by_its_own_ground_truth_is_listed.py` rewritten (the
bundle is released, an old listing is taken off).

## re-cut: every boundary explicitly accepted or moved

WHY: a person must at least look at every single boundary: the fixer cannot save and cannot send the video out of re-segmentation until each boundary has been explicitly accepted as already correctly placed or corrected. A fixer save stamped every cut as
a person's (`boundary_source: "human"`) whether or not it was walked, and its walk record
(`guided_walk`) was keyed by the boundary's position, which shifts on a move, removal or addition --
nothing read it, and a later answer could overwrite an earlier one.

WHAT IS BUILT:
- `hand_cuts`: `BOUNDARY_CALLS_KEY = "boundary_calls"` (one entry per cut, keyed by frame:
  `{frame, action: accepted|moved|added|removed, shown_frame, by, at}`), `called_frames` (reads
  `boundary_calls`, else what survived of an older `guided_walk`), `uncalled_boundaries`,
  `uncalled_reason`, `RECUT_REMAINING_REASON`. `release_after_hand_cuts` refuses ("NOT released")
  while a cut is uncalled.
- `resegmented.resegmented_since_entry`: a hand save after entry counts only when every cut is a
  call. Every way out of the re-segmentation queue asks it (return scan, Clear, Release finished
  videos, the fixer's release). `resegmented.carried_calls`: the calls kept when the fixer reopens a
  video (same visit, or sent back with `RECUT_REMAINING_REASON`).
- Segmentation fixer (`fix_segmentation_widget`): answers kept in `_calls` keyed by the cut's
  current frame; the walk goes to the next unanswered boundary; manual add = "added", drop/remove =
  "removed"; Reset clears all; Save refuses while any cut is unanswered and writes `boundary_calls`.
- Step 2b boundary screen (`segmentation/review_widget._save_validated`): writes `boundary_calls` for
  the boundaries it marks reviewed (accepted, or moved when the frame changed). It still saves with
  unreviewed boundaries (it is also the by-hand standalone screen), but such a save no longer
  releases a video from the re-segmentation queue.

DATA: past fixer saves with boundaries left unwalked: those still in the re-segmentation queue stay there and are listed again in the fixer for
their remaining boundaries; the others can be sent back to the queue by a person's command
(`mousereach-route-to-queue --queue deep_review --reason "segmentation: boundaries not all
explicitly accepted/corrected" <video>`).

Tests: `tests/test_recut_every_boundary_is_a_persons_call.py` (new); fixtures in six existing test
files now write `boundary_calls` for a complete hand save; `test_boundary_review_saves_a_persons_cuts`
gains the unreviewed-boundary case.

## review windows claim the video they show

WHY: two review windows could otherwise be handed the same video (each picks by priority and a
random draw, with nothing saying another window had it open): work done twice, and on a pellet both answered the later save would win. A claims folder `REVIEW_ROOT/.review_claims` holds one marker per open review window.

WHAT IS BUILT: `review/review_claims.py` -- `claim`, `release`, `touch`, `holder`, `release_all`
(at exit). Marker `<REVIEW_ROOT>/.review_claims/<video>.review`, created by
`watcher/claim_marker.take` (exclusive create; holder `<host>/<user>`, per process). The triage /
re-segmentation review window claims in `_pick_eligible` (a bundle another window holds is skipped)
and in `load_from_manifest` (a deliberate open of a held video warns and opens); the claim is let go
on the next pick, Browse, a failed load and `closeEvent`; every saved answer touches it. A claim of
the same login whose process ended is taken over; any claim untouched for `IDLE_AFTER_S` (1 hour, by
the file server's clock) is broken. The segmentation fixer claims in `_load_bundle` and skips a held
video. The folder is created by the first window that claims (nothing creates it at install); the
return scan does not read it.

Tests: `tests/test_review_window_claims_its_video.py`.

## triage answers record every reach and the causal reach's checked frames

WHY: the triage tool must EXPLICITLY record every other reach of the
segment as a miss when a causal reach is named; 'untouched' / 'no reach interacted' => every reach of
the segment recorded as miss; a causal answer includes the person checking that causal reach's
start/end (always, even if not asked) -> human-declared reach bounds. Untouched segments: no reach bounds judged. And: what a person said is the result every later step uses.

WHAT IS BUILT (review side only; making the results step, kinematics and exports read these fields is
separate work):
- `causal_review_io.segment_reach_calls` and two new record fields written by `build_segment_record`:
  `human.reach_calls` (one entry per detected reach in the segment -- `causal` / `miss`, with whose
  frames they are) and `human.causal_reach_bounds` (`{start, end}` the person checked). Field names
  are the constants `REACH_CALLS_KEY` and `CAUSAL_BOUNDS_KEY`. `_answer_signature` counts the checked
  frames as part of the answer.
- `answer_problem` refuses a touched answer whose causal reach's frames were not checked, or whose
  checked frames are reversed or outside the segment.
- Review window: the reach picker always shows "Causal reach: its first and last frames (correct
  them only if they are wrong)" (filled from the picked/typed/pinned reach); `_collect_answers_unchecked`
  passes the segment's reaches and the checked frames; `_restore_answers` puts saved frames back.
  There is no Checked tick: naming the reach confirms its frames (the
  box stays in the code, hidden, and no longer gates the answer).

Old answers are unchanged: they keep no `reach_calls` / `causal_reach_bounds`, and are still accepted
as stored; a person changing one must check the frames.

Tests: `tests/test_triage_answer_records_every_reach.py` (8 of 8 fail on the commit before); fixtures
in four existing test files add the checked frames to complete causal answers.

## human answers feed every later step

What a person said is the correct result, and every step after it -- reach detection,
outcomes, reach assignment, kinematics and the database -- uses it; nothing downstream works out again
what a person decided. A filed video is final: none of this changes a filed video's results.

**Ground-truth cuts are a person's cuts.** When every cut in a video's `<video>_unified_ground_truth.json`
is determined, the segmentation step (`segmentation/core/batch.process_single`) writes those cuts as the
video's cuts through the segmentation fixer's own save (`review/hand_cuts.apply_ground_truth_cuts`):
`boundary_source: "human"`, `cuts_source: "ground_truth"`, `corrected_by` (who determined them),
`corrected_at` (when they were written), `algo_boundaries` (the cuts they replaced), `ground_truth_file`
and `ground_truth_determined_at`. The replaced segments file and every output of the old cuts are archived
to `_archived/segmentation_before_human_fix_<time>/` and removed, so reach detection, outcomes, reach
assignment and kinematics run again on the person's cuts; answers given on pellets whose frames moved are
dropped (the re-cut rule; no longer asked again). Not applied: a file with any undetermined cut (the tool seeds its list with
the algorithm's cuts); cuts identical to the segments file's; a fixer save newer than the ground truth's
newest determination; a folder in the filed tree; a video locked for a publication; Easy/Flat trays. Also
applied when the segmenter fails on the video. A video returning from a review queue starts at
segmentation when its ground truth has cuts its segments file does not hold
(`watcher/resume_point.current_start`).

**The contact frame is never attached to a reach it is not in.** The contact frame is an artifact: nothing may depend on it for a reach a person picked. The features
step puts the pellet's `interaction_frame` on the causal reach only when the frame lies inside that
reach; otherwise the reach's `interaction_frame` and `distance_to_interaction` are null and its
`*_at_contact_*` measures are empty. The algorithm's contact frame would otherwise stay on the pellet when a person picked a different reach, and be exported with that reach although it lies outside it. A reach
the algorithm picked always holds its frame (reach assignment picks the reach containing it), so
nothing changes there. No extractor version change: filed videos keep their files until a kinematics
re-run happens for another reason.

**Triage answers are the results.** The review records the triage window
saves are read by the truth layering (`review/truth_resolver.py`) and the features step:

* `human.causal_reach` = {reach_id, start, end} names the causal reach (unchanged).
  `human.causal_reach_bounds` = {start, end} are that reach's frames as the person checked them (the
  window always asks; also read from the `human.reach_calls` entry called causal with `bounds: human`):
  `_apply_reviewed_bounds` puts them on the reach (detector frames kept as
  `algo_start_frame`/`algo_end_frame`, `reach_source: human_review`, apex outside dropped, extent
  cleared), so its kinematics are measured over the person's frames; for a reach the detector missed
  they are its frames. A reach whose frames ground truth determined keeps them.
* `human.reach_calls` = [{reach_id, start, end, call: causal|miss, detected, bounds}, ...]: the call on
  every reach of the pellet the answer settles; each `miss` is a person's known miss.
* Every reach in the features file carries `reach_outcome` and `reach_outcome_source`
  (`feature_extractor.reach_outcome_of`): the causal reach the pellet's outcome; every other reach of a
  pellet whose causal reach is known, or that is untouched, `missed`; null while the causal reach is not
  known. The source is the person's (`human_review`/`ground_truth`) when a person named the causal
  reach, answered untouched or listed the reach; else `reach_assignment` / `algo`.

The four algorithms' own files (`_reaches.json`, `_pellet_outcomes.json`, `_reach_assignments.json`)
stay the algorithms' calls: they are what the evaluation of each algorithm compares a person's answer
with. The person's answer is applied where the result is made (the features file), which is what the
exports and the database read.

## a reach before the first cut belongs to no pellet

A reach that starts before the first cut belongs to NO pellet: attaching it to the nearest segment (always segment 1) would count, measure, assign and export it as one of pellet 1's.

In `reach/core/before_first_cut.py` (the one rule: a reach whose START frame is before the first
segment's first frame):

* Reach detection (`reach/core/span_to_reaches.build_video_reaches`) writes such a reach into the
  reaches file's top-level `reaches_before_first_cut` list (id, frames, apex; ids still run in time
  order), into no segment, and flags nothing.
* Outcome detection still receives it in its reach list, exactly as before (the cascade places reaches
  by its own windows, which start at the first cut), so no outcome call changes.
* Reach assignment (`assignment/cli._reaches_list`, `assignment/v2/assign.py`) writes it `unassigned`,
  `segment_num: null`, `before_first_cut: true` -- also when an older reaches file put it in segment 1.
* The ground-truth layering (`review/truth_resolver._apply_gt_reaches`) puts a ground-truth reach that
  starts before the first cut into `reaches_before_first_cut`, never into segment 1 by the segment
  number the tool seeded it with.
* Kinematics (`kinematics/core/feature_extractor.extract`) reads an older reaches file with the reach
  moved out of segment 1, measures it for no pellet, still uses its frames as a neighbour of the other
  reaches (anchored path), and lists it in the features file's top-level `reaches_before_first_cut`.
* The exports (`export/resolved.load_resolved_videos`, `kinematics/analysis/reach_export.py`) and
  MouseReach's database sync (`sync/database.sync_features_file`) take such a reach out of segment 1
  when they read a features file filed before this; the filed file is not changed.
* A kinematics-only re-run of a filed video does not count the reach leaving segment 1 as a change of
  a filed decision (`kinematics/core/filed_decisions.decisions_of_features`).
* One exception, because what a person said is correct: a reach a PERSON credited as pellet 1's causal
  reach stays pellet 1's (`before_first_cut.person_credited`). A reviewer's causal pick can start one to a few frames before the first cut. In the kinematics step the person's pick, matched by its frames, is added back to
  pellet 1 as the person's reach, so the answer is kept there as well.

No version number changes: no algorithm's call changes (outcomes get the same input; the assignment's
only difference is that such a reach is `unassigned` instead of a `miss`/`triaged` of pellet 1).


## single-machine role

WHAT WAS WRONG. A lab with one PC could not run the whole pipeline. A machine ran exactly one of the two watcher programs (watcher.mode "dlc_pc": cut and pose, then hand the pose on; "processing_server": take posed videos in, analyse, gate, take reviewed videos back, file). A "dlc_pc" with also_process on analyses and files what it posed, but through its own older copy of the analysis, which has no review return: every video the gate sent to triage or deep review stayed there for good, whatever a person answered. And a fresh install became a pose-only "dlc_pc" without being asked: the role came only from a lab profile.

WHAT HOLDS NOW.

- A third role, watcher.mode = "standalone" (src/mousereach/watcher/standalone.py), for a lab's only MouseReach machine. It runs the two EXISTING programs on the same PC, unchanged: a posing half (the GPU node's program, with also_process off, so it hands each pose on through Processing/Posed) and a processing half (the processing server's program: intake, analysis, quality check, hand-score comparison when configured, review gate, review return, kinematics, filing). No step has a third copy; a fix to either program reaches a single-machine lab too.
- One pass (the "Run the pipeline now" button, Watcher Control's Run Once, `mousereach-watch --once`) runs the posing half until nothing is left, then the processing half until nothing is left: one press takes a recording in Unanalyzed/Multi-Animal to filed results in Analyzed/<project>/<cohort>/, or to a review queue. After a person finishes a review, the next pass takes the video back and files it.
- The automatic watcher (`mousereach-watch`, or Start) runs both halves at the same time, each in its own thread: the graphics card poses while the processor analyses. A stop request (watcher_stop.flag, the Stop button) stops both after their current item; a pause pauses both.
- Two databases, as two machines would have. THE watcher database (watcher.db_path, default <processing folder>/watcher.db) is the processing half's; every tool reads it (status, review tools, Run All Steps, crystallize). The posing half keeps <processing folder>/watcher_posing.db for the recordings it has cut and the videos it is posing. WHY separate: the processing half registers a posed video only if it does not know it yet; one shared database would know every video from the posing half and never take any in. So `mousereach-watch-status` counts a video from the moment it is posed; cutting and posing show in the machine's status report (Processing/.node_status).
- Each half has its own temporary folder (watcher_working for the posing half, watcher_working_processing for the processing half), so the processing half stopping first never clears a crop the posing half is writing.
- Every check that meant "the machine that analyses and files" now accepts the single machine too: the start-up checks (it needs both lists: the posed folder and Processing, AND a GPU, ffmpeg and the DLC model), Run All Steps (runs on the processing half's program), crystallize/uncrystallize, the unresolvable-video retry and sweep, the dashboard's re-run of an unresolvable video, and the dry run (which previews both halves). An unknown watcher.mode is refused at start instead of running as a pose-only node.
- Setup asks. `mousereach-setup` begins with "Is this the ONLY machine that will run MouseReach in your lab?" (default yes on a new machine with no role from its settings or a lab profile; default no on a machine with a multi-machine role). Yes writes mode standalone, also_process off, the watcher on and a named watcher.db_path, and builds the pipeline folder's layout and pipeline_versions.json (which the watcher refuses to start without) without a separate command. No asks "g" (graphics-card PC) or "p" (processing machine); a processing machine without a db_path gets <processing folder>/watcher.db. The pipeline folder and the processing root must be different folders (both hold a folder named Processing); setup refuses the same folder for both. The Setup tab has the same choice ("What this machine does") and a field for the DeepLabCut model, and writes the same settings (wizard.role_settings, wizard.make_pipeline_folder).
- The lab-profile template (src/mousereach/setup/lab_profiles.json.example) has a "Single machine" profile.
- sqlalchemy is a core dependency (pyproject.toml). It was only in the [sync] extra, and a watcher installed with a plain `pip install -e .` could not reach its coordination database and cut no recording.
- Requirement unchanged: the single machine needs an NVIDIA graphics card for posing (CPU posing is not supported).


## run chosen videos by hand; Run All Steps retired

A person must be able to run everything by hand, easily, from the window and the command line, with the same steps as the watcher.

- The Run Pipeline tab has two buttons. "Run the pipeline now" runs everything waiting (one pass of this machine's watcher, as before; the same as `mousereach-watch --once`). "Run chosen videos..." asks for video files and runs each one now through the watcher's own handlers for that video (watcher/run_one.py: run_chosen_videos, the code the Run All Steps tab ran for one video); `mousereach-run-videos <file> ...` is the same from a terminal. Each chosen video ends filed, held in a review queue (with why), not run (with why), or failed (with the error); the tab lists one line per video. The Pipeline Dashboard has a "Run pipeline" button that does exactly what "Run the pipeline now" does: both call `pipeline/batch_widget.py: run_the_pipeline_now`, which runs the Run Pipeline tab's own widget (`_run_once`, one pass of this machine's watcher); when the window has no Run Pipeline tab the dashboard makes and docks one. The dashboard's button is enabled exactly when the tab's button is (it follows that button, which the tab sets by `batch_widget.run_pipeline_allowed`). There is no second implementation of the pass.
- What is not run, and why: a filed video (filed results are final; a person reopens one only with an explicit command such as the dashboard's "Re-run video"), a video held in a review queue whose review is not finished (one whose review is finished is taken back and run: see "run chosen videos takes back one finished review"), a crystallized video, a video the watcher does not know, and anything while a watcher already runs on this machine.
- On a single machine (watcher.mode "standalone"), a chosen video that has no pose yet is posed first by the machine's posing half, with that half's own handlers (adopt the single, pose it, hand the pose on), and a chosen multi-animal recording in Unanalyzed/Multi-Animal is cut first (the posing half's own cut), then each of its videos is run. A recording that has not yet stopped changing for the stability wait is not cut yet, and says so.
- Retired: the greyed-out "Select Specific Files...", "Clear Selection" and "Reprocess All..." buttons (Reprocess All deleted every segments, reaches and outcomes file in Processing, a person's cuts included, and is not brought back), and the Run All Steps tab (Run chosen videos does the same for one or many). pipeline/run_all.py stays as a thin name for scripts; it calls run_one_video.
- After a release, the person is told how the video gets back: every release message (Clear in the review tool, "Release finished" on the Review Queues tab, `mousereach-review-release --clear`) now ends "It goes back into the pipeline at the next pass: by itself within about 2 minutes when the automatic watcher runs; otherwise press 'Run the pipeline now' ... (or run mousereach-watch --once)" (review/after_release.py). WHY: they said only "the watcher picks it up", which on a machine where nobody runs the watcher was never true.


## one-PC walkthrough

docs/STANDALONE_LAB.md, linked from the top of README, walks a lab with one PC from install to spreadsheet without reading code: install; mousereach-setup answering "only machine" (single-machine role, pipeline folder and pipeline_versions.json built, watcher database named); the naming rule with good and bad examples and where a misnamed file goes (Processing/Quarantine); where to drop videos; Run (button or `mousereach-watch --once`; chosen videos with "Run chosen videos..." or `mousereach-run-videos`); the review loop (review, then Run again, because without the automatic watcher nothing takes a reviewed video back until a pass runs); Export results (tab or `mousereach-results`); what the main columns mean; and what each common failure means. It states the hardware a single machine needs: an NVIDIA graphics card (posing on the processor is not supported), ffmpeg, and a trained DeepLabCut model with MouseReach's body parts (none is shipped).


## a video is filed under the name a person gave it

A video is always processed and filed under the name a person gave it; the pipeline does not look
for another tray that fits its results better. `hand_scores.check()` compares a video with its OWN
tray's hand-score row only and never returns `label_mismatch`. So:

- The watcher holds no video as a label mismatch. A video that agrees with its own row goes on to
  filing; a pellet that disagrees is flagged and goes to triage as an ordinary bench disagreement.
- A triage bundle is not moved out of the queue as a label mismatch (`review_return._bench_act`),
  and `mousereach-bring-current` does not refuse a video as a label mismatch.
- A hold written to an attention list by an older version is restored after a restart as a plain
  hold, checked again once, and then goes on as named.
- `mousereach-label-mismatch`: `--list` and `--decisions` still read what was recorded;
  `--sheet-error`, `--name-wrong` and `--labels-right` are refused (exit 1, nothing recorded). The
  decisions file `<NAS>/review_records/label_decisions.jsonl` is kept.
- A `sheet_error` decision already on record stands: that video is filed with its disagreement
  recorded (`"hand_scores": {"verdict": "sheet_error", "decision": {...}}`), never sent to triage
  over it. Recorded `name_wrong` and `labels_right` decisions do not change anything.
- The status screens (`mousereach-watch-status`, the census's `held_for_label_mismatch`) and a
  database tool reading the attention lists find no label-mismatch item; no report lists suspected
  tray swaps.

**Why.** The name a person gave is what the pipeline uses, so the question whether the name or the
sheet is wrong is not asked.

Tests: `tests/test_label_mismatch_hold.py` (no hold, a recorded sheet error still files, the CLI
refuses decisions).


## a person's answer is always applied

**The rule.** An answer a person gives -- ground truth, a
deep-review (re-segmentation) answer, a triage answer -- is ALWAYS applied,
automatically, with no hold, no queue and no question. When answers about the
same pellet disagree, the highest wins: ground truth > deep review > triage. A
ground-truth "uncertain" is no answer (a lower layer's concrete answer stands).
An answer applies to the pellet whose frames it was given about, as long as that
pellet's frames have not changed since (re-cut rule). Naming a pellet's causal
reach also makes every other reach of that pellet a miss; picking a detected
reach confirms its frames. "Filed is final" protects filed results from
ALGORITHM re-runs only -- never from a person's answer.

**What the pipeline does now -- three places.**

1. **Before filing (every video).** The archive step checks the features file it
   is about to file: is every person's answer for this video in it? If one is
   missing (an answer saved after the kinematics step, ground truth sitting
   beside the filed results, anything), the step makes the features file again
   right there, with the answer applied, checks again, and files. Nobody is
   asked. Only if the file cannot be made again (no pose file, an unreadable
   answer file) is the video held as "not filed: no kinematics (a person's
   answer could not be applied before filing (...))", and the failed-video retry
   runs it again later; it is never filed without the answer.
   (`ProcessingOrchestrator._apply_answers_before_filing`, called by both filing
   paths: the processing server's `_archive_to_nas` and a processing GPU node's
   `_archive_locally_processed`.)

2. **A filed video's kinematics-only re-run never holds.** Per pellet: a person's
   answer that applies now decides the outcome and the causal reach, whether or
   not the filed results already had it; an outcome or causal reach no person
   decides stays exactly as filed (the causal reach found again by its frames),
   so no algorithm re-decides a filed video. The reach list is the filed reaches
   file with a person's reaches applied. A re-cut that voided an earlier answer
   is not asked again here: the filed decision stands on that pellet. What
   differs from the filed results is written in the processing log
   (`feature_extraction completed: ...; differs from the filed results: pellet 3:
   outcome displaced_sa -> untouched (a person's answer: ground_truth); pellet 7:
   outcome kept as filed (retrieved; worked out now: triaged, no person's answer
   decides it)`). (`kinematics/core/filed_decisions.settle_against_filed`.)

3. **The version scan finds every filed video that lacks an answer.** As before,
   it re-runs a filed video's kinematics when a review or ground truth was saved
   or changed after filing (by the content fingerprints in the manifest). Two
   additions:
   - a manifest with NO ground-truth record (made before the record existed) and
     a ground-truth file beside the video: owed. Before, "the file is older than
     the manifest" counted as applied.
   - **the content check**: for a filed video with a review or ground truth that
     the records call applied, the scan reads the filed features file and checks
     that every answer is in it (outcome, causal reach by frames, every reach a
     person placed). One that lacks an answer is marked 'outdated' for a
     kinematics-only re-run, with the reason "a person's answer is not in the
     filed features file: <pellets>" in `mark_reason` (which keeps the scan's
     two-way door from lifting the mark). Each scan checks at most 150 videos
     (a few small files each); a checked video is not checked again until its
     features file, review or ground truth changes, so the first pass over the
     whole archive is spread over several half-hourly scans. The scan summary
     counts `answers_checked`, `answers_check_deferred` and `answers_missing`.
   (`kinematics/core/answers_applied.unapplied_answers`,
   `ReprocessingScanner._answers_missing`, `pipeline.manifest.ground_truth_applied`.)

**Saving an answer for a filed video.** Nothing to press and nothing to clear:
save it in the triage window, the re-segmentation tools or the ground-truth tool
as usual. The watcher's version scan (at start and every 30 minutes) marks the
video for a kinematics-only re-run, and the re-run (about a minute) applies the
answer to the filed results. No algorithm runs again. One exception remains: a
review that says a segment is really another pellet (a mislabel) still sends the
video to the re-segmentation queue, because that answer asks for new cuts, which
only a person can set.

**Why.** Two paths could let a video be filed with features that lack answers people had given:
- *Ground truth beside the filed results that the run never found.* The
  extractor looked for ground truth in the folder it ran in and in an index of
  the processing tree, never beside the filed video. A re-run whose ground truth sat in Analyzed applied none, and when the manifest predated the ground-truth record the scan's time rule called the older file applied. The extractor therefore also looks in the video's filed folder, and a missing record counts as not applied.
- *Answers the filed results carry on the wrong pellet, or not at all, while the
  manifest says the review was applied.* Matching review answers by pellet NUMBER puts, after re-cuts or renumbering, an answer on the neighbouring pellet (a causal reach from the next pellet's frames, an outcome
  copied from a record about other frames). The stamp says only that a run SAW the review, so nothing would look again; the content check reads the features file itself, before filing and in the scan.
Tests that reproduce both: `tests/test_human_answers_always_applied.py`
(`test_a_run_finds_ground_truth_filed_beside_the_video`,
`test_the_version_scan_reruns_a_filed_video_whose_features_lack_an_answer`), and in
`tests/test_version_scan_start_stage.py`
`test_ground_truth_older_than_a_manifest_without_a_stamp_is_owed`.

**What a person may notice.** Filed videos with an answer their results lack are re-run for kinematics (the content check paces it). Their numbers in the database change at the next import, only where a person's answer says so. Recordings whose videos have
ground truth but no ground-truth record in the manifest are not counted complete
(and so not retired from the intake) until that re-run has stamped it.

**Where it lives.** `kinematics/core/answers_applied.py` (the content check),
`kinematics/core/filed_decisions.py` (`settle_against_filed`),
`kinematics/core/feature_extractor.py` (`resolve_decisions`: the extractor's
decisions without the pose, shared by the extractor and the check; ground truth
looked for beside the filed video), `watcher/orchestrator.py`
(`_apply_answers_before_filing`, `_make_features`), `watcher/reprocessor.py`
(`_answers_missing`), `pipeline/manifest.py` (`ground_truth_applied`). Tests:
`tests/test_human_answers_always_applied.py`,
`tests/test_kinematics_only_rerun_keeps_filed_decisions.py`,
`tests/test_version_scan_start_stage.py`.
## an answer a re-cut voided is dropped, not asked again

SUPERSEDED by "after every re-cut the answers follow their frames" below: no earlier answer is
dropped any more. Kept as the record of the earlier rule.

RULE. After a person saves a re-segmentation, reach detection, outcomes
and reach assignment run again on the person's cuts and their answers replace the earlier
algorithm answers (unchanged). A person's earlier answer on a pellet whose frames did not move
still carries over (unchanged; `causal_review_io.answer_survives_recut`). When a person's earlier answer is VOIDED because its pellet's frames changed in the re-cut (or nothing shows which cuts it was given on), it is not asked again automatically. It is simply
dropped: kept in the review file as a record, applied nowhere, and the pellet takes the re-run
algorithms' call. The pellet goes to triage only if those algorithms flag it, by the same gate
rule as any new video. The same holds for a segmenter re-cut.

WHY. Were a voided answer asked again, every moved pellet would send its video to triage with the pellet flagged `answered_before_recut`, whether or not the algorithms had any
doubt about it. The person who re-cut has already said that pellet is different footage; the old
answer is about a question that no longer exists.

WHAT HOLDS NOW. The change is in one place, `causal_review_io.recut_voided_segments` (the
function's name is kept for its callers). It no longer names pellets whose answer the re-cut
voided. It still names one case: an answer the re-cut rule KEEPS (pellet unmoved) that a save put
aside under `unmatched_answers`, where no reader applies it -- answers saved under the earlier
"void everything" rule can sit there. Those pellets are still asked rather than given the
algorithm's call over an answer that stands. Everything that reads it follows unchanged: the
review gate (`review_gate.recut_voided_open`, `evaluate_gate`, `run_gate`'s `flag_recut_voided`),
the results step (`truth_resolver` -> `applied['recut_voided']` ->
`feature_extractor.RecutVoidedAnswers`, answered in the watcher by
`review_gate.route_recut_voided_to_triage`), bring-current's flagging, and the fixer's status line
(`hand_cuts.asked_again_note`, which now counts only those unmoved aside answers).

SCOPE. Forward-looking. Nothing already filed is re-run or re-opened, and nothing in the triage
queue is touched: a bundle already there with a pellet flagged `answered_before_recut` keeps its
flag in its outcomes file and is answered as it stands. Deployed to the processing server's C:
copy separately; until then the server runs the earlier rule.

Tests: `tests/test_recut_one_span_rule.py`, `tests/test_recut_voided_answers_are_dropped.py`
(renamed from `test_recut_voided_pellets_are_asked_again.py`),
`tests/test_recut_voids_earlier_answers.py`, `tests/test_segmenter_recut_voids_earlier_answers.py`:
a moved pellet's answer is dropped and the gate passes the video when the algorithm flags nothing;
the same pellet goes to triage, for the algorithm's reason, when it does; an unmoved answer kept
aside is still asked, by the gate, the results step and the watcher's route.

## A person's cuts are never questioned by length

WHAT CHANGED. No automated check judges the length, spacing or count of a video's segments when a
person made the cuts (`boundary_source: "human"`) or confirmed them (a `cuts_confirmed` record in
`<video>_segments.json`: `{"by": <who>, "at": <when>, "note": <why>}`). One rule decides it,
`causal_review_io.cuts_taken_as_made`. It is used by:

- the "segment too short to be a pellet presentation" rule (`triage_status._too_short_segments`,
  so the review gate and the return scan never send such a video to re-segmentation for it, and the
  review matching never drops an answer for it -- every reader that derives `human_segmentation`);
- `triage_status.segmentation_failed` (the segmenter's low-confidence / reference-quality notes
  no longer mark a person's cuts as failed);
- the quality check's boundary-count test (`pipeline/triage.check_structural`);
- the old segmentation triage classifiers (`segmentation/core/triage.classify_segments` and
  `classify_segments_graduated`): a person's cuts are "good" / "auto_approved".

WHY. A recording with an irregular tray cadence has segments of uneven length
that are nevertheless correct. Its hand-drawn cuts would be questioned by checks written to catch
the SEGMENTER's mistakes (a missed or extra tray advance). A person's word on the cuts is final;
asking again wastes the reviewer's time and can never change the answer.

NOT changed: the re-cut records (`cuts_set_at`, `replaced_cuts`) still read only
`boundary_source: "human"`, because they read fields only the segment fixer writes. Nothing writes
`cuts_confirmed` automatically: it is added to a segments file by hand (written to a temporary
file and swapped in), when a person confirms a video's cuts. Readers that do not know the key
ignore it.

How to confirm a video's cuts: add the `cuts_confirmed` record to every copy of its segments file
(the filed one and any queue copy), and record the reason as a Flag Session note
(`causal_review_io.flag_session`) so it reaches the features files and the database export as the
session's marker. The flag holds nothing.

Tests: `tests/test_confirmed_cuts_not_questioned_by_length.py`.


## a run started by hand puts back what an interrupted run left mid-step

**What was wrong.** A watcher sets a video to `archiving` while it files it (`dlc_running` while
it poses, a recording to `cropping` while it cuts), and nothing selects those states as work. What
puts such a row back in the queue is the start-up put-back (`_reclaim_orphaned_work`), and it ran
only when the AUTOMATIC watcher started. On a machine where nobody starts it -- everything is run
from the Run Pipeline tab -- a window closed, a crash or a power cut part-way through filing left
the video in `archiving` for good: **Run the pipeline now** passed it over, and **Run chosen
videos...** refused it with "is being filed right now", which was not true.

**What holds now.** Every run a person starts does the same put-back first:

- **Run the pipeline now**, Watcher Control's **Run Once** and `mousereach-watch --once`
  (`run_once`): after the stop / pause check, before anything else. On a single machine both
  halves do it, each for its own states.
- **Run chosen videos...** and `mousereach-run-videos` (`watcher/run_one.py`): each watcher program
  the run builds does it first -- the processing program before the chosen video is looked up, the
  posing program before a chosen video is posed and before a chosen recording is cut.

So a video left in `archiving` is filed by the next press, a pose left in `dlc_running` is posed
again, and a recording left in `cropping` is cut again. Nothing else about the put-back changed: it
is the watcher's own method, with its own side effects (on the posing program it first stops a pose
worker a dead watcher left running; on the processing program it also re-reads this machine's
hand-score holds and sets aside local copies of videos already filed).

**Only while the run holds the one-watcher lock.** The put-back is a fact rather than a guess only
because the lock (`watcher/singleton.py`) proves no other process is working on the row. A run that
could not take the lock (it does not exist on a system that is not Windows, or the call failed)
puts nothing back; the pass logs that, and a chosen video found in `archiving` is refused with the
reason and "press Run the pipeline now, or run it here again". The callers say whether they hold
the lock (`watcher_lock_held`, False unless set); the automatic watcher's own start is unchanged.

**The hand-score holds are read once.** The processing program's put-back reads them itself, so a
chosen-video run reads them separately only when the put-back did not run.

**What a person sees.** `mousereach-watch-status` lists videos in `dlc_running` / `archiving` and
recordings in `cropping`, and says which presses put them back when no watcher is running.

Where it lives: `watcher/orchestrator.py` (`_reclaim_for_a_person_started_run`, `run_once`),
`watcher/run_one.py` (`_put_back_interrupted_work`), `watcher/standalone.py`
(`watcher_lock_held`), `watcher/cli.py`, `watcher/control_widget.py`. Tests:
`tests/test_by_hand_run_reclaims_interrupted_work.py`.


## no watcher database yet: settled before anything runs, and every refusal says what to press

**What was wrong.** On a machine where nobody starts the automatic watcher, the watcher database
file does not exist until the first whole pass: Setup names it (`watcher.db_path`) but never
makes it. A new lab whose first try was **Run chosen videos...** was refused with "There is no
watcher database ... Check the processing folder in mousereach-setup; nothing was started" -- Setup
could not help, and on a single machine "nothing was started" was untrue: the posing half had
already posed the video, and a chosen recording had already been cut, before the check was
reached. Other tools answered the same missing file with "start the watcher on this machine once",
"Run 'mousereach-watch' first" or "run it on the machine whose watcher database holds it" -- none
of them a step a by-hand user can or needs to take.

**Three reasons, three answers** (`watcher/db_location.py`: `open_watcher_db_if_present` now says
which, `no_watcher_db_remedy` words the remedy once for every tool):

| Reason | What it means | What the person is told |
|---|---|---|
| cannot be named | this login's settings cannot be read, do not exist, or name no `watcher.db_path` where one is required | what to fix in the settings (Setup tab / `mousereach-setup`); nothing is created or guessed |
| named, file not there | no pass of the pipeline has run on this machine yet | press **Run the pipeline now** once (or `mousereach-watch --once`): the first pass makes it; no automatic watcher and no other machine is needed |
| there, cannot be opened | damaged or locked file, no permission, drive away | a fault on this machine, not a setup step; nothing was changed |

The tools that take their words from there: the dashboard's database buttons,
`mousereach-route-to-queue`, the watcher commands that need an existing database
(`mousereach-watch-status`, `-reprocess`, `-quarantine`, `-process-animal`,
`mousereach-version-check`, `mousereach-crystallize` / `-uncrystallize` and the rest of
`watcher/cli.py`), `mousereach-repose-videos`, Watcher Control's "Retry a collage",
`mousereach-filing-time`, the archive migration, bring-current and the review-bundle stager. None
of them creates a database, as before.

**Run chosen videos settles the question first** (`watcher/run_one.py`, `_database_refusal`),
before the posing half poses anything and before a recording is cut:

- cannot be named -> refused with the settings fix; nothing made;
- named, file not there -> **the run makes it**, and goes on. It makes it only at the path every
  tool resolves (`resolve_watcher_db_path`), only on a role that analyses and files (the run is
  refused on any other role before this), and only while it really holds the one-watcher lock. A
  run that could not take the lock makes nothing and says "press Run the pipeline now once";
- there, cannot be opened -> refused as a fault on this machine; the file is not touched.

**Why the run may create it, when the rule used to be "never".** The decoy the old rule guarded
against is an EMPTY database at a path the watcher does not use, or beside a database a running
watcher writes elsewhere. Every case is still excluded: a login that cannot name its database gets
nothing; nothing is made at a guessed or default path; an existing file is never replaced; and the
lock means no watcher is running on the machine at that moment -- exactly the conditions under
which "Run the pipeline now" has always made the same file at the same path. (As with that button,
a login whose settings name a WRONG path gets a file there; the remedy text for a missing file
says how to check the path against a running watcher's.)

Tests: `tests/test_no_watcher_database_yet_says_what_to_press.py`; the old pin "refused and none
is created" in `tests/test_run_all_steps_runs_the_watcher.py` was changed on purpose and states
the new rule; `tests/test_tools_never_create_a_decoy_watcher_db.py` still holds for the tools.


## run chosen videos takes back one finished review

**What was wrong.** On a machine where nobody runs the automatic watcher, a video a person had
finished reviewing came back into the pipeline only through a whole pass (**Run the pipeline
now**), which first works through everything else that waits -- on a single machine, a posing
backlog of hours. **Run chosen videos...** refused every video in a review queue, finished or not,
with "It goes on by itself once its review is finished": the review WAS finished, and with no
watcher nothing moved it.

**What holds now.** Choose the video with **Run chosen videos...** (the file in its queue folder,
any copy of it, or just its name with `mousereach-run-videos <video name>`):

- its review is finished -> it is taken back into Processing and run now, from the step it was
  held at, with every later check; it ends filed, or held again if something new needs a person;
- its review is not finished -> nothing is moved and the line says why, in the return scan's own
  words: how many pellets are still to answer, that its cuts were not set since it arrived
  ("not re-segmented: ..."), that it has not been released, or that its return was refused (with
  the log line that says why) -- and names the Review Queues tab;
- its bundle is still being built (its files are in the queue's `.incoming` folder, where a route
  into the queue assembles them) -> nothing is run or moved, and the line says exactly that: there
  is no review to finish yet, and a route in progress is never raced.

A file picked from a folder that is only a leftover kept for a person (it holds the note
`LEFT_FOR_A_PERSON.json`) does not hold the video: the run goes by the watcher's record and works
on the watcher's own copy, and that folder is not touched.

**The words cost the automatic watcher nothing.** The scan builds a per-video sentence only for a
caller that asked for one (`said=`); on the watcher's own scan none is built.

**How, and why this way.** There is still ONE way a video leaves a review queue: the watcher's
return scan (`review_return.scan_review_queues`). It takes an "only these videos" filter
(`only=[...]`), and the chosen-video run calls it for the chosen video
(`run_one._take_back_from_review`). So the finished-review test, the claim against a second mover,
the all-or-nothing move and the resume point are the watcher's; `run_one` moves no file. A second
set of rules for a by-hand return could have re-run a video under a reviewer.

A filtered call does to its videos what the unfiltered scan does to them (including the scan's own
moves of an unfinishable triage bundle to re-segmentation), and for every other video it is a
no-op: other bundles are passed over before the budget count (not deferred, not read); the status
cache is not pruned (pruning by what a one-video call saw would drop every other video's cached
status); the unfinished-route repair does not run. The wait after an earlier refused return is
forgotten for the chosen video first, because a person choosing it is asking for the return to be
tried now.

**The automatic watcher's scan is unchanged.** Its call has no filter: same cap per scan, same
cache pruning, same unfinished-route repair, same waits.

**What is unchanged.** A video is still never run beside a running watcher, with a stop requested,
while paused, or on a role that does not analyse; those checks now come before the queue question
instead of after it. On a single machine a queued video is not handed to the posing half.

Where it lives: `watcher/review_return.py` (`scan_review_queues` `only=` / `said=`,
`forget_return_backoffs`), `watcher/run_one.py` (`_take_back_from_review`, `where_refusal`).
Tests: `tests/test_run_chosen_takes_back_one_finished_review.py`.


## one press takes back every finished review, and says how many

**What was wrong.** The review return was built for a watcher that runs all day. Three of its
limits are right for that loop and wrong for a person who presses **Run the pipeline now** and
waits for the result -- and none of them was shown in the window:

- **Ten per queue per scan.** A scan returned at most ten videos from each queue (now a time
  budget on top of ten: see "the review return's budget is time, not only a count"), so a long
  queue never starves the work loop. A pass scanned once: a person who had
  finished twelve reviews got ten back, and the other two stayed in the queue until the next
  press, with no word.
- **An hour's wait after a refused return.** A return that cannot go ahead (a file in the way, no
  pose found) is not tried again for an hour, kept in memory for as long as the window is open. A
  person who had just removed the cause pressed Run and nothing happened.
- **The first scan waited for the clock.** A scan is due 120 seconds after the last one, and the
  stamp of "the last one" starts at 0.0. Python's monotonic clock has no defined starting point, so
  on a machine where it reads less than two minutes when the pass starts, the first scan was
  never due and the pass did not look at the review queues at all.

**What holds now, for a pass a person started** (`run_once`: **Run the pipeline now**, Watcher
Control's **Run Once**, `mousereach-watch --once`; on a single machine, its processing half):

1. The waits after refused returns are forgotten, so each is tried once more at the press.
2. The review queues are scanned before the scan phase, always, whatever the clock reads.
3. After everything waiting has been worked, the pass scans the queues again and works again,
   until a scan acts on nothing. Each scan still returns a bounded number per queue, so returning stays
   interleaved with running; the pass simply does not stop while finished reviews remain. A video
   whose quality hold a scan lifts goes back to the posed folder and is registered and run in the
   same pass. The number of scans is bounded (enough for every bundle in the queues at the start,
   plus two), so a video that goes straight back into a queue cannot keep a pass going for ever;
   a stop request or a pause is asked before every round, as before every item.
4. The pass leaves one line: **"Review: N video(s) taken back from review, M not finished (still
   in the review queues; open them from the Review Queues tab)."** N counts videos taken back into
   Processing; M counts videos that still have a live bundle in a queue (a video in both queues
   counts once). The Run Pipeline tab shows it under the Run button after the pass;
   `mousereach-watch --once` prints it; it is in the log. If the pass was stopped early the line
   says so.

**The automatic watcher is unchanged.** Its loop (`run`) and its scan phase call none of this:
one scan every two minutes, the per-queue budget of each scan, an hour's wait after a refused return.

Where it lives: `watcher/orchestrator.py` (`run_once`, `_run_once_drain`, the hooks
`_person_pass_begins` / `_person_pass_after_drain`, `ProcessingOrchestrator.pass_summary_line`),
`watcher/review_return.py` (`forget_return_backoffs`), `watcher/standalone.py`,
`watcher/control_widget.py`, `pipeline/batch_widget.py`, `watcher/cli.py`. Tests:
`tests/test_person_started_pass_takes_back_every_finished_review.py`.


## every message that says a video moves on names the button

**What was wrong.** Many messages promised movement that only a running automatic watcher
delivers: "it goes on by itself once its review is finished", "the watcher re-injects the video
automatically -- no further action", "they re-enter automatically within ~2 minutes", "awaiting
pickup (~2 min)", "the watcher will automatically reprocess them", "it goes on once they are
imported". On a machine where everything is run by hand none of that happens until a person
presses a button, and the message did not say which.

**What holds now.** The sentences are kept in one module (`review/after_release.py`: `NEXT_STEP`
after a release, `AFTER_REVIEW` for a video still held, `TAKEN_BACK_HOW` for guides, `RUN_AGAIN`
for the press itself) and each says both halves: by itself within about two minutes when the
automatic watcher runs; otherwise press **Run the pipeline now** on the Run Pipeline tab
(`mousereach-watch --once`) -- and, for one held video, **Run chosen videos...**. They are used by:

- the review window (its two guides, the Clear tooltip, "Saved review ...", "Review complete --
  released back to the pipeline"), the segmentation fixer and the boundary screen ("Released back
  to the pipeline. ..."), the Review Queues tab (guide, intro, the release button's tooltip and
  question, "already released, waiting for the next pass"), `mousereach-review-release`, and the
  review-bundle stager's refusal of a live bundle;
- the chosen-video run (`watcher/run_one.py`): a `[HELD]` line names the Review Queues tab and what
  takes the video back; a hand-score hold names the press after the scores are imported; a
  `[FAIL]` line names both presses that run the video again and how they differ;
- `mousereach-watch-reprocess` (a held video) and `mousereach-version-check --mark`.

**A refusal names what blocked the run.** The watcher's check before starting work
(`_run_once_blocked`) returned only yes or no, and the chosen-video run reported every block as
"paused or a stop is requested (watcher_stop.flag)" -- also when the shared drive was away. The
check now records which of the three fired, and the run says it (`run_once_block_says`): a stop
request (the flag file, and that it is deleted when the stop or update is finished), a shared
drive that is not answering (with since when), or a pause (with its reason). The check itself,
and what the automatic watcher does with it, are unchanged.

**A video parked after an intake miss is offered to the watcher's scan.** The intake parks a posed
video as `unresolvable` when its files were not all in the posed folder when it looked; the
posed-folder scan puts such a row back once they are (and keeps the one-hour wait after a failed
copy). The chosen-video run asked that scan only for a video with no row, and refused a parked one
with "this machine has no file for it". It now asks the scan for a parked row too, and if the
video is still parked says what to do: put its video and pose in the posed folder and run it
again.

**A login that was never set up is sent to Setup.** A login with no settings file, or whose
settings never say what the machine does (`watcher.mode`), is read as the default role, a
pose-only graphics-card PC, and was told to "run the video on the processing machine". It is now
told to open the Setup tab and choose what the machine does. A graphics-card PC whose settings do
name its role gets the role refusal as before.

Tests: `tests/test_release_message_says_how_to_run_again.py`.

## after every re-cut the answers follow their frames

RULE. One rule for every re-cut on every video -- a person's cuts in the segmentation fixer or
from ground truth, the segmenter's new cuts, a re-run from segmentation a person ordered. Each
earlier answer stands on the new pellet that is the same presentation as its frames (the old and
new stretch hold more than half of each other, no other presentation takes more than a tenth of
either, every frame the answer names lies inside: `causal_review_io.answer_is_same_presentation`).
The answer's own frames must be a pellet of the cuts this re-cut replaced (recorded in the
segments file): an answer given on older cuts (two re-cuts ago) or with no record of them is never
placed on a guess, because the neighbouring old presentations a merge would take in are unknown.
Any other earlier answer (a merge, a split, older cuts, no frames recorded) is kept in the review
file, applied nowhere, and asked again in triage with the earlier answer shown in words, on the
pellet holding most of its frames AND on every pellet holding a frame it names (its causal reach,
an interaction frame, an ignore window: `pellets_for`), so the pellet holding the reach never
takes the algorithm's call unasked.
Two earlier answers in one new pellet are asked with both shown; when they differ, neither is
applied. Notes and rechecks follow the same way; no save drops one. An answer is never applied to
a pellet whose frames do not hold it. Before, this held only on a video with an ordered re-run in
its history; on any other video an answer on a pellet whose frames moved at all was voided and
not asked.

HOW. `causal_review_io.recut_of` builds every re-cut with `by_frames` set, and `recut_keys`
writes `cuts_by_frames` on every re-cut, so `recut_verdict`, `index_review_by_segment`,
`recut_voided_segments` and `earlier_answers_on` take the by-frames path for every video. The
ordered re-run's history (`answers_follow_frames_since`, `segmenter_recut_by_frames`) is still
written and carried by every writer, as a record only: no reader chooses a rule by it. The
callers are unchanged in code and follow: the review gate (`recut_voided_open`,
`flag_recut_voided`, `evaluate_gate`) places more answers and asks the ones it cannot place; the
results step (`truth_resolver.resolve_truth_layers` -> `applied['recut_voided']` ->
`feature_extractor.RecutVoidedAnswers`, answered in the watcher by
`review_gate.route_recut_voided_to_triage`) applies the placed answers and refuses until the rest
are asked; `triage_status`, `route_cli`, `release_cli` and the review window count and restore the
placed answers; the fixer's status line (`hand_cuts.asked_again_note`) counts the pellets that
will be asked; exports read the features file and so carry the placed answers. Segmentation
itself is not changed.

SCOPE. Nothing filed is reopened or changed. Filed videos were filed by the earlier rule, under
which an answer on a moved pellet of a video without re-run history was voided; counted by today's
rule such an answer would look "not applied". So the two paths that touch filed results decide
re-cuts by the rule the video was filed by (`causal_review_io.rule_filed_videos_were_filed_by`:
by frames only with the ordered re-run's history, carried on each pellet as `cuts_rerun_history`):
the version scan's content check (`answers_applied.unapplied_answers(..., rule="filed")`, from
`ReprocessingScanner._answers_missing`) does not mark a filed video for an answer that rule
voided, while an answer that rule applied and the features file lacks still marks it as before;
and a kinematics-only re-run of a filed video (`FeatureExtractor.resolve_decisions` with
`keep_filed`, checked before filing with the same rule) neither asks nor applies such an answer.
A video waiting in a queue is not re-read while it waits; when it next passes the review gate or
reaches the kinematics step, its earlier answers are placed by their frames or their pellets are
asked in triage.

Tests: `tests/test_recut_one_span_rule.py`, `tests/test_recut_voided_answers_are_dropped.py`,
`tests/test_recut_voids_earlier_answers.py`, `tests/test_segmenter_recut_voids_earlier_answers.py`,
`tests/test_rerun_answers_follow_their_frames.py` (their names are kept; their cases now place or
ask), and `tests/test_rerun_answers_never_lost_after_recut.py`, whose guard runs every sequence on
a video with and without a re-run in its history; `tests/test_recut_answers_never_applied_on_a_guess.py`
(successive re-cuts, the reach's pellet asked, filed videos unchanged).

## the outcome and reach assignment algorithms end with added steps (6.2.0 / 2.2.0)

**What changed.** The pellet outcome algorithm (6.1.0 -> 6.2.0) and the causal reach assignment algorithm (2.1.0 -> 2.2.0) each gained added last
steps (`mousereach/added_steps`): a frozen chain of checks, kept outside the package and verified by hash lists before each run, that settles pellets
the earlier steps send to a person and leaves the rest. They run in normal processing after reach assignment, once per outcomes file and only when a
pellet is open; `added_steps.run_in_normal_processing` (on unless false) switches them off. Their calls are algorithm output in the video's own
outcome and assignment files, each naming the steps that decided; they never write a review record and never touch a pellet a person answered. When
the chain cannot run the video goes on as before and the reason is logged.

**Not sure and could not run are kept apart.** A pellet the chain judged and a rule held back is NOT SURE: recorded with the rule, the video is
done. A video on which the chain could not judge every open pellet COULD NOT RUN: nothing is decided for it, the cause is recorded
(`added_steps_could_not_run`), its files keep the versions the earlier steps stamped (6.1.0 / 2.1.0; the steps raise them only on a complete turn),
and it is tried again at its next pass. A failed stage is tried a second time inside the run (`added_steps.attempts`). A video one of the chain's own
lists names is given to the chain with copies of those lists that leave it out (`added_steps/chain_launch.py`), so the chain reads the bundle's own
files; the chain's files are not changed. The watcher logs a could-not-run as a WARNING and as a `failed` line of the `added_steps` step in the
processing log. The take-back checks the chain once before it sends a lot, prints the lot's result (videos run, pellets decided, pellets not sure by
rule, videos that could not run by cause; also written beside the list file, with a list of the videos to send again), ends with an error when a
video could not run, and stops sending further videos when more than 3 videos or 5% of the lot could not run (`added_steps/lot.py`);
`--lot-report` gives the same for videos a running watcher has done since.

**What it does not change.** Filed videos: the version change re-runs none (`watcher/reprocessor.filed_is_final`). The floors a returning video's
outputs are held to (`minimum_versions`): not raised. Videos waiting in a review queue: they keep their outputs and do not pass the steps by
themselves; `mousereach-rerun-from-segmentation --added-steps [--calls-from <folder>] --list <file> [--preview]` sends them through.

**Going back.** The commit before this change is tagged; the declaration file is copied beside itself before the versions are raised. Reverting the
merge and redeploying restores the previous algorithms; pellets the steps settled stay as written until their video's outcome step runs again.

Tests: `tests/test_added_steps.py`, `tests/test_added_steps_take_back.py`, `tests/test_filed_is_final.py` (the raised versions). Performance
record: docs/ALGO_3_OUTCOME_CASCADE.md and docs/ALGO_4_REACH_ASSIGNMENT.md.

## release note: the tray-chain segmenter (3.0.0) is the tool's segmenter

What changed. The tray-chain segmenter (`segmentation/v3`, 3.0.0) cuts every video the pipeline processes; the run marker of an ordered re-run is no longer what selects it. The declared segmenter version went from 2.2.4 to 3.0.0 (`pipeline_versions.json`; `pipeline/versions.py: code_stamped_versions` reads `segmentation/core/engine.py: declared_segmenter_version`). The previous segmenter (multi-proposer, 2.2.4) stays in the code and runs only where `segmentation.algorithm: "multi"` (lab or personal settings) or `MOUSEREACH_SEGMENTER=multi` names it. Segments files are no longer written with `segmenter_trial`; a file that carries it is a cut of this same segmenter. The word "trial" is gone from command help, previews, the re-run button's question and the docs.

Why. Scored on 250 videos (4,996 segments) against boundaries people set, the previous segmenter had 2,429 segments right and 2,567 wrong; the tray-chain segmenter has 4,896 right, 5 wrong and sends 95 to a person. Its boundaries sit a median of 3 frames late.

What it costs. About two and a half minutes a video in a worker process at idle priority (the previous segmenter took seconds), and the segmentation step now needs the video beside the pose for every Pillar tray: it is fetched before the step as the outcome step fetches it, and a node that has no video parks the video as unresolvable. A video the segmenter is unsure of goes whole to the re-segmentation queue, as it did for ordered re-runs.

What does not move. A filed video is final: the raise marks none outdated, re-runs none, re-queues none (`reprocessor.filed_is_final`; `tests/test_filed_is_final.py`). The segmenter's floor stays 2.2.3 (`DEFAULT_MINIMUM_VERSIONS`; `minimum_versions` not edited), so cuts of 2.2.3 and 2.2.4 stay accepted: a video waiting in the triage queue or the re-segmentation queue, held for its hand scores, or returning from a queue keeps its cuts and resumes where it would have. A waiting video is cut by the tray-chain segmenter only by a person's order (`mousereach-rerun-from-segmentation`). A video in Processing when the new code starts is either resumed after segmentation (its existing cuts pass the floor) or, when its run starts at segmentation, cut by the tray-chain segmenter with every later step run on those cuts; no video keeps reaches or outcomes made on other cuts than its own.

Stricter for every run than the previous segmenter was: a segments file that exists but cannot be read is left as it is and the step fails as infrastructure (retried), and an error while writing the cuts is infrastructure too.

Going back. Set `segmentation.algorithm` to `multi` in the lab settings (no deploy), or revert the commit and deploy; the code before the change is tagged `pre-new-segmenter-default-<date>` and `pipeline_versions.json` was copied beside itself under that name.

## the added steps put back a missing input of the frozen chain from its permanent copy

The frozen chain reads three small files by a fixed path in a folder that is not permanent (a session's scratch folder on the processing machine): `paths.json` (its list of videos it holds in its own cache, read by `extract_v1_prod.py`), `answered_spans.json` (read by the same stage for every video) and `pack/index.parquet` (read by `ep_run_prod.py`). For a video its lists do not name it reads nothing else there: the per-video files under `v1` are only looked for, and are built in the run folder when absent. When that folder is cleaned, every video ended as "could not run" at the hash check.

`added_steps/runner.py: restore_missing_inputs` runs before each chain run and before a lot's preflight. The lab settings name the files (section `added_steps`, key `restore_missing_inputs`: a mapping of the path the chain reads to its permanent copy). A file that is missing is put back only when the permanent copy's sha256 is the one a hash list of the settings (`hash_file`, `extra_hash_files`) records for the path the chain reads; it is copied beside the target, hashed again and moved into place in one step, and one WARNING names what was restored. A copy that does not match, a copy that cannot be read, or a path no hash list names restores nothing: the steps could not run, with that as the recorded cause, and the video is tried again at its next pass. A file that is present but changed is not replaced; the hash check refuses it as before. The chain's own files are not edited. Tests: `tests/test_added_steps.py` (restored and run; mismatch, unreadable copy and unrecorded path are could-not-run).

## checker answers: open pellets decided by the blind AI checkers

What the checkers decided is written down as a person's triage and re-segmentation result is, by the same code; the only difference is the name it is
saved under, exactly `decided by the checkers`. `review/triage_answers.py: save_answers` is the triage windows' save without the window: review file,
lasting copy, review index, and a call on every reach of the pellet (the chosen one `causal`, the others `miss`). It refuses per segment, with the reason,
where a person answered, noted or asks about the pellet, where the frames are not exactly a pellet, where the reach is not exactly one detected reach and
where the cuts are in doubt. An answer of the checkers may replace an earlier one of theirs, never a person's.

So the answer reads downstream as `outcome_source` `human_review` with `reviewed_by` `decided by the checkers`, `human_corrected` true; it follows its
frames across re-cuts and survives re-runs as a person's does, and it outranks a later algorithm. Exports are told apart by `reviewed_by` only. No
interaction frame is stored or made up (a person's save stores none either).

**One answer that no longer fits does not hold back the video.** An answer whose frames are no segment's, whose reach is not exactly one detected reach of
the segment, or which the table gives twice with different results is set aside: that segment stays open for a person, the video's other answers are saved,
and the command's sentence for the video and `--lot-report` name the set-aside frames with the reason. The whole video gets nothing when a file or review
copy cannot be read, a review window has it open, or its own files disagree about its segments (the reaches file stores a segment as other frames than the
cuts give it, or the outcomes file has no record of it). A segment open because the hand-scored sheet disagrees is answered like any other.

`mousereach-rerun-from-segmentation --checker-answers <answers_all.csv> --list <videos>` saves the agreed answers of the batches that passed every hidden
test pellet for waiting triage videos (`mousereach/checker_answers/apply.py: save_rows`), then takes the videos back; rows not saved are listed with
their reason and do not hold up the video's other segments. A video none of whose rows can be saved is not taken back.

**Answers written the old way.** An earlier writer put a `checkers` block into the outcomes file and `checkers` marks into the assignments file, without a
review record (source `checkers`). Readers still understand those files, and the watcher puts the old reach marks back on an assignments file written anew.
`mousereach-convert-checker-answers` (window: "Convert old checker answers...") turns them into the new form: it saves each answer through
`save_answers`, then gives the two algorithm files back the algorithms' own call, keeping the replaced files in
`_archived/outcomes_before_checker_conversion_<time>`. Segments a person answered or that no longer fit are set aside with the reason. A second run
changes nothing. A filed video's results files follow when the watcher's version scan runs the results step again; the command lists those videos. An old
answer that an earlier re-run already removed from the files cannot be converted: send the answers table again.

Tests: `tests/test_save_answers.py`, `tests/test_checker_answers.py`, `tests/test_convert_checker_answers.py`.

## a recording of the wrong frame size is not cut as it is

The cut takes each animal's video from a fixed place in the picture, so a recording made at
another canvas or output size would be cut in the wrong places and nothing would say so. After
the recording-issue check and under the same claim, `_process_collage` reads the file's frame
size from its header (`watcher/recording_size.py`). The expected size is
`CropSettings.COLLAGE_WIDTH`x`COLLAGE_HEIGHT`, or `watcher.collage_expected_size`. Another size:
`watcher/recording_repair.py` `repair` is tried. It accepts only the whole 4x2 picture shrunk with
black bars (rectangle from the per-pixel maximum of frames across the recording; shape, straight
black bars, tile seams and a countable frame number required), encodes it to
`<name>.resizing.tmp` (libx264 crf 14, audio copied), checks it, moves the original to
`Unanalyzed/Multi-Animal_Original_Size` (`Paths.ORIGINAL_SIZE_KEPT`) and gives the new file the
name; the cut then runs in the same pass. A stop between the two moves is finished or undone by
`recover`, called once per scan before the intake is read; it leaves a temporary file written in
the last two minutes alone (another machine is between its moves). A recording program starting
stops the repair like a cut, and the stop flag stops it too (a cut finishes first). It needs
ffmpeg 5.1 or newer (`-fps_mode`); an older one ends as failed, original untouched. "Cannot tell" is remembered by file size and time and not examined again. Not repaired:
the file is neither cut nor moved, the claim is released, the row goes to `failed` with
`wrong recording size: ...`, and it is listed in `attention/<host>_recording_size.json`. The
usual failed-collage retries read the size again. A size that cannot be read: not cut, asked
again after ten minutes. Cutting by hand (the prep window and command) does not check the size.
The main loop also calls `periodic_settings_check` (before the shared-drive and pause checks, so
it runs while paused): at the first turn and every ten minutes it reads OBS's active profile
(read only), lists a wrong size in `attention/<host>_recording_settings.json` and shows one
message box per episode (`watcher.recording_size_check`, default true).

By hand: `mousereach-fix-recording-size` and the "Wrong-size recordings" window
(`video_prep/resize_dialog.py`), both `recording_repair.repair_many`.

Operator's description: docs/RECORDING_ISSUES.md. Tests: `tests/test_recording_size.py`,
`tests/test_recording_repair.py`.

## held-back videos in the re-segmentation queue can be released when a person chooses them

A video whose cuts a person set after it arrived, sent there for something other than segmentation and with pellets open ("held back"), could be released only by the review window's Clear button, one at a time. `mousereach-review-release VIDEO ... --clear` (or `--clear --held`) and "Release held videos..." on the Review Queues tab now release them through the same function as the other releases (`review/release_cli.release_finished`), on Clear's condition (`resegmented_since_entry`: every cut set or confirmed since arrival). The plain `--clear` and "Release finished videos" still never do: the routing reason is a concern a person has to have seen, so it is listed with each video and the video must be chosen. One whose reason changed since the list was made, or that is open in a review window, is left.


## the pipeline stops for the recording window too

A machine that records does no pipeline work while it records. The function that
stops a crop or a pose part-way (`_recording_abort_reason`: a listed recording
program, or the whole recording window) is also asked by the processing
watcher's pipeline run before each step (segmentation, reach, outcomes,
assignment, checker answers and added steps, the checks) and by a lane before it
starts a video; the drain already asked before every item. The step in hand
finishes. The video stays 'processing' and its row records the first step still
to be done (`resume_stage`), so the next run goes on there under the rule of
`watcher/resume_point.py`: a finished output is reused when its version and pose
are current. The processing log gets a 'pipeline' / 'stopped' line. The checks
and kinematics are one stage and are not stopped between. A machine with no
recording settings is unchanged.
Tests: `tests/test_pipeline_stops_in_recording_window.py`.

## automatic lanes

`watcher.pipeline_lanes` "auto" leaves the number of lanes to the watcher
(`watcher/lanes.py`, `LaneController`); nobody tunes it. `watcher.resource_share`
(percent, default 75) says how much of the computer it may use.

- Processors: those the process is allowed. A job object's limit across
  processor groups is read from the job.
- Ceiling: the share of those processors / 3, and the share of the memory /
  2.5 GB, the smaller; at least 1, at most 32. Measured per lane (two filed
  videos' pipeline steps on copies): 1.5 (with the added steps) to 2.8 processors on average, 10 at
  the peak; 2.0 to 2.4 GB committed at the peak.
- Every 15 s of a drain the watcher reads how busy the allowed processors are
  (all programs, a pose beside it included) and the free memory. One lane more
  after two looks 15 points under the share with memory for two more lanes; one
  less after two looks over the share, or at once when less than (100 - share)
  percent of the memory is free. A running lane is never stopped: a lower
  number only means no new video starts until fewer run. Idle lane processes
  are ended when memory is short.
- Each change is logged (`Pipeline lanes: 8 -> 9: ...`). The count is in the
  node status report and in `<processing folder>/lanes_status.json`, which the
  setup window reads (`watcher/resource_share.py`: `current_resource_use`,
  `validate_resource_share`).
- A run of chosen videos is not controlled this way: it takes more than one
  lane only when `watcher.pipeline_lanes` is a number or `--lanes` says so.

Tests: `tests/test_automatic_lanes.py`.

## a machine that is not ready takes no pipeline work

A step whose input is missing records "could not run" and the video goes on
without it, so a machine short of an input would give worse results than
another. The processing watcher (and the processing half of a single machine)
asks first (`watcher/readiness.py`): the shared pipeline folder (when one is set), the shared lab
settings file (readable), the watcher database, the shared record, a configured
external database, and, when the settings have an `added_steps` section that is
on: the frozen chain and its hash lists, the programs that start it, its working
folder and video lists. While anything required is missing no pipeline work is
taken: the watcher reports itself paused with the reason, logs it once, and
lists each missing input in `attention/<host>_not_ready.json` (the dashboard's
"Needs your attention"). Posing is not affected. The answer is kept for 10
minutes. `mousereach-watch-status --ready` lists every input as present or
missing and exits 1 when a required one is missing.
Tests: `tests/test_pipeline_readiness.py`.

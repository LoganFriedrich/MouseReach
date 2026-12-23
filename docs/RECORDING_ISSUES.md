# Recording issues: recordings that failed

This page is for anyone who records, reviews, or looks after the pipeline. You
do not need to read any code.

## What a recording issue is

Sometimes a recording fails: the recording program stops after a fraction of a
second, the file is empty, or it cannot be opened at all. Such a file is not a
recording of a session, and cutting it into one video per mouse only gives eight
empty videos for a reviewer. The pipeline therefore **checks every multi-animal
recording before it cuts it**. A recording that fails the check is a
**recording issue**.

A recording is a recording issue when any of these is true:

| Check | Setting (in `~/.mousereach/config.json`, section `watcher`) | Default |
|---|---|---|
| It cannot be read as a video at all (an empty file is this case) | -- | -- |
| It is shorter than a few minutes | `recording_min_minutes` | 5 |
| It has too few frames | `recording_min_frames` | 3000 |
| It is far too small for its length | `recording_min_kb_per_second` | 5 |
| Its first frame, or a frame near its end, cannot be decoded | -- | -- |

The defaults are far below any real session and far above any recording that
stopped by accident. Change them only if your sessions are much shorter.

If the check itself cannot run (ffmpeg is not installed, or the shared drive did
not answer), **nothing is set aside**: an outage is never taken for a failed
recording.

A recording whose program was killed part-way can have a video in it but no
length written in its header. Such a file is NOT called failed for that: its
length and frames are measured by reading the whole file, and it is judged on
those.

## Where it goes

The recording is moved from `Unanalyzed/Multi-Animal` to

    Processing/Review/_Problematic/

with a reason file beside it, `<recording name>.recording_issue.json`, which
says in plain words what was wrong (for example
`recording issue: 4 frames, 0.08 s -- the recording failed`), the
measurements, who or what found it (the intake check on a named machine, or a
person) and when, and which single-mouse sessions the recording was meant to
hold. Its `what_it_means` line is worded for the case: it names the fault the
automatic check found, or, for a recording a person set aside although the
check passes it (an over-long one, for example), says that a person set it
aside and that the check found nothing wrong. Only the first kind is called
`recording failed`; the second is listed as `recording set aside`.

If a different file of the same name is already in _Problematic, nothing is
moved or renamed: the recording stays in the intake, is not cut, and after a
few attempts is listed for a person ("could not be set aside") to compare the
two.

It is **never cut, never reviewed, and never deleted**. No machine tries it
again. Its sessions will never have reach data or kinematics; their hand pellet
scores, if the trays were scored, are kept as usual.

## Where you see it

* `mousereach-watch-status`: a section "Set aside as RECORDING ISSUES", one line
  per recording.
* The Pipeline Dashboard: listed under the red panel, one line per recording.
  It is not shown as an alarm: there is nothing left to do in the pipeline.
* `mousereach-recording-issue --list`: every recording set aside, with its
  reason, and every single video a person set aside as unusable with the
  **Bad video, or a segment is missing** button (docs/REVIEW_TOOLS.md).
* The pipeline census (`mousereach-census`): the sessions of such a recording
  are counted as `recording_issue`, never as waiting.
* The database tool (mousedb): its Where Is My Data tab and the cohort's
  FIX THESE file say `recording failed: <recording>, <reason>`, the list of
  hand-scored sessions without a video says `recording_failed` instead of
  `missing`, and the session rows of the exports carry the reason. That is
  where a person **acknowledges** it once (see the mousedb guide, "A recording
  that failed").

## Setting a recording aside by hand

If you know a recording failed, or it must not be cut for a reason the automatic
check does not look for (for example a camera left running, so the recording is
far too long), on any machine with MouseReach. This has no button in a window;
it is a command:

```
conda activate mousereach
mousereach-recording-issue "<recording file name>" --reason "<what happened, in plain words>" --by "<your name>"
```

Give the recording's file name as it is in `Unanalyzed/Multi-Animal` (or the full
path to the file). Every watcher stops trying to cut it at its next scan,
whichever machine you ran the command on.

When the command refuses, it prints one line starting with `[FAIL]`, moves
nothing, and ends with an error. The exact lines:

| When | What it prints |
|---|---|
| The file is not found | `[FAIL] <name> is not in the intake (Unanalyzed/Multi-Animal) and is not a file path. Nothing was moved.` |
| No `--reason` was given | `[FAIL] say why with --reason "...". Nothing was moved.` |
| The recording was already cut | `[FAIL] <name> was already cut into single-animal videos by <machine>; its singles are handled on their own. Nothing was moved.` |
| Another machine is cutting it now | `[FAIL] <name> is being cut by <machine> right now. Wait for it to finish, then deal with the singles. Nothing was moved.` |
| A different file of the same name is already set aside | `[FAIL] a file named <name> is already in <folder>; nothing was moved -- compare the two and keep the right one` |
| The shared pipeline folder is not set up on this machine (seen only when a full path is given; with a bare file name the "not in the intake" line above is printed instead) | `[FAIL] the shared pipeline folder (nas_root) is not configured` |

The "already cut" and "being cut" checks read the shared coordination database.
On a machine that cannot read it they are skipped, so run the command where the
watcher runs.

To see what the automatic check says about a recording, without moving
anything:

```
mousereach-recording-issue "<recording file name>" --check
```

## The frame size of a recording

The recording program (for example OBS) must record at **1920 x 1080**: both its
base (canvas) size and its output size (in OBS: **Settings > Video**). The cut
step takes each mouse's video from a fixed place in that picture, so a recording
of any other size would be cut in the wrong places.

The watcher reads the size of every multi-animal recording just before it cuts
it. Only the size is checked, not what the picture shows.

**The recording program's settings are checked too**, so that a wrong size is
seen before anything is recorded. When the watcher starts, and every ten minutes
after that (also while it is paused for recording), it reads the settings of
OBS's active profile. It only reads them. If the base (canvas) or output size is
not the expected one:

* a box on that PC, once: **Recording size is wrong** -- "The recording program
  is set to 1120x1020 (canvas) / 1120x1020 (output). It must be 1920x1080.
  Recordings made like this cannot be cut. Fix it in the recording program:
  Settings > Video, then record." (the numbers are the ones found);
* a line at the top of the Dashboard's red panel and in
  `mousereach-watch-status`, naming the PC and the profile;
* a warning in the watcher log.

When the settings are right again the line is removed. The box does not come
back until the settings go wrong again or the watcher is restarted. At every
start the watcher log has one line beginning `Recording size check:` that says
what was read (`-- OK`, `-- WRONG`, or `no recording program settings found on
this machine`). If which profile is active cannot be told, every profile is
checked. Nothing is checked while the watcher is not running. To switch this
settings check off, set `"recording_size_check": false` in the `watcher` section
(recordings are still checked before they are cut).

### A shrunk recording is brought to the right size

One kind of wrong size can be repaired: the whole picture of eight boxes,
recorded **shrunk, with black bars** around it. The watcher finds the picture in
the frames themselves, encodes it again at the right size under the same name,
and cuts it as usual. A person can do the same for one, some or all recordings:

* window: **Wrong-size recordings...** in the cropping window
  (`mousereach-crop-window`), or **Resolve... > Bring to the right size...** on
  the Dashboard's red panel. Press **Find all** (or **Add files...**), then
  **Check (changes nothing)**, read what each row says, then **Bring to the
  right size...** and confirm. It takes several minutes per recording.
* command: `mousereach-fix-recording-size --all --dry-run`, then without
  `--dry-run`; or name the recordings. `--help` says the rest.

**The original is never deleted or overwritten.** It is moved, unchanged, to
`Unanalyzed/Multi-Animal_Original_Size` on the same drive (a recording given by
a path outside the pipeline folder: a `Multi-Animal_Original_Size` folder beside
it). The new file is checked first (size, number of frames, frame rate, sound,
it opens). If a file of that name is already kept, nothing is done. If the work
is stopped half way, the next run (two minutes or more later) finishes it or
puts the original back. It stops, leaving the recording as it was, when a
recording starts on that PC; the watcher's repair also stops on its stop flag.

**A recording that was already cut** (in `Analyzed/Multi-Animal`) can be
repaired too, but the single-animal videos made from the shrunk picture are
**not replaced**: afterwards use **Redo a recording...** (Dashboard, Pipeline
Overview tab), or `mousereach-watch-unresolvable --forget-recordings`.

**It is refused, with the reason, when it cannot be told for sure:** no black
bars, bars that are not clean black, a picture that does not have the shape of
the expected size (part of the eight boxes may be missing, or a whole side of
boxes is black), lines between the boxes that are not where a 4x2 grid has them
or cannot be seen, a black recording, or frames that cannot be counted. Such a
recording is examined once and not again while the file is unchanged.

**What happens to a recording of the wrong size that cannot be repaired**

* It is **not cut, not moved and not deleted**. It stays in
  `Unanalyzed/Multi-Animal`.
* Its recording row on that machine is marked failed with
  `wrong recording size: <size>, expected 1920x1080 -- the recording program's
  canvas/output size is wrong. Not cut. Not brought to size: <why>`
* The Pipeline Dashboard lists it at the top of the red panel, and
  `mousereach-watch-status` lists it under "Listed by the watchers for a person".
* The watcher log has a warning with the same words.
* The watcher tries a failed recording a few times (`max_retries`). Each try
  reads the size again and again does not cut. After that it is also listed with
  the recordings that used up their retries.

If the size cannot be read at all, the recording is not cut at that moment; it
is tried again ten minutes later, and after three tries it is listed for a
person.

**What to do.** Set the recording program back to 1920 x 1080 so that new
recordings are right. The wrong recording itself stays where it is for a person
to decide about.

**To have one cut anyway** (only when the eight pictures really are where the
cut step looks for them, because the places it cuts do not change with this
setting): on the machine that cuts, add
`"collage_expected_size": "<width>x<height>"` to the `watcher` section of
`~/.mousereach/config.json`, restart its watcher, and, if the recording has used
up its retries, press **Retry a collage...** in Watcher Control (or run
`mousereach-watch-reprocess --collage "<recording file name>"`). Take the setting
out again afterwards: while it is there, recordings of the normal size are held.

## The zoom and aim of each camera

The eight boxes of the recording picture come from eight separate cameras. Later
steps use raw pixel positions and distances, so the apparatus has to look the
same size and sit in the same place in every box. A camera that was bumped,
swapped for another kind, or whose source was re-made in the recording program
still records, and the singles are still cut; they just show the apparatus at
another size or place than the videos before.

**How to check.** On the recording PC, with the trays in front of the boxes,
the lights as for recording and nothing covering the coloured reference squares:

1. In the recording program save a still of the whole picture at full size
   (OBS: right-click the preview, *Screenshot*). It must be 1920x1080. A
   screenshot of the program's window made with the screen-capture key is
   scaled and is refused.
2. Window: the cropping window (`mousereach-crop-window`), button
   **Check camera alignment...**; choose the still(s), and the program's scene
   file if the new crop and scale are wanted (OBS: `basic/scenes/<name>.json`
   in its settings folder), then **Check**.
   Command: `mousereach-check-box-alignment still.png --scene "<scene>.json"`.

**What it measures, per box.** The coloured square is found by colour and shape
anywhere in the box's picture (a far-off camera is still measured; a square
that cannot be found for sure is "not found", never guessed). The centre of its
crosshair is the position mark. The zoom is read from the spacing of the tray's
cells (the pitch), which repeats over many cells and is exact to a small
fraction of a pixel; without a tray in view the square's width is used and the
report says so (less exact: glare and exposure change the width by a few
pixels, and the squares are not all the same apparent size).

**The target** is one for every box (`video_prep/box_alignment_targets.json`):
crosshair at x 84, y 452 of the 480x540 box picture, tray pitch 39.5 px, square
width 49 px; on target within 8 px in position, 1.2 px in pitch (4 px in
width). These are the medians of filed recordings, the scale and place the pose
model and the pixel thresholds were built on. A lab names its own file in the
lab setting `"box_alignment": {"targets_file": "<path>"}`; a file may also give
single boxes targets of their own.

**What it says, per box.**

* `on target`.
* `fix in the recording program`: with the scene file, the crop (left, top,
  right, bottom), scale and position to set are listed for all eight boxes:
  `now` and `new` for a box that is off, `keep` for one that is on target. Type
  the crop in, then set the source's size to exactly 480x540, then its position.
  Zoom is corrected first, the position for the new zoom. The scene file is
  written by the recording program when a setting changes or it closes; give
  the file as it is now, or the numbers start from old values.
* `fix in the recording program, leaving N px at the top EMPTY`: the camera's
  own picture ends before the wanted view (the apparatus sits too high in it
  and the top crop is already 0). The picture is then drawn N px lower in its
  box and cropped that much more at the bottom, so it still ends on the box's
  lower edge; the strip above stays black. The crosshair is on target and the
  scale is not touched: set only the crop and the position, not the size. The
  strip shows nothing the camera had a picture of. (The same for another side.)
  Moving the camera would fill the strip; the line says by how much, as a note.
* `CAMERA MUST BE MOVED`: only when that strip would be wider than 60 px.
* `square not found`: covered, washed out or out of view. Take another still.

It changes nothing in the recording program: it reads the still, the targets and
the scene file, and the numbers are typed into the recording program by a
person. Exit code 0 when all eight are on target and no box shows a wrong
camera, 1 otherwise, 2 when the input cannot be used; `--json` for a
machine-readable result.

## The right camera in each box

Cameras of one make can share a serial number, so after a restart or a re-plug
the recording program can hand a source the camera of another box. The picture
looks fine; every number from it is then filed under the wrong box. The same
check (window and command above) therefore has a second part, **box identity**.

Each box carries a handwritten mark on the pale strip above its coloured
square. In the picture it is far too blurred to read, so it is not read: the
strip of each box is compared with a picture of that strip saved earlier, the
**reference marks**.

**Save the reference marks once**, on a day the boxes are known to be in order
and on target: window button **Save marks as reference...**, or
`mousereach-check-box-alignment still.png --save-references`. They are small
pictures in a dated folder under this user's MouseReach settings folder
(`box_identity/<PC>/`), not in the repository; older ones are kept and the
newest of each box is used. A box that is off target is not saved (`--force`
saves it anyway), because its strip would be cut at another zoom or place than
in later checks. Saving lists how far each mark is from the most similar other
one; a mark reported as "rather like" or "too like" another box should be
redrawn bolder and different, and the references saved again. Save again also
after a mark is redrawn or a camera is set anew.

**What it says, per box.**

* `is box N (margin M)`: the strip matches its own reference (likeness at least
  0.85) and no other reference comes within 0.15 of it.
* `LOOKS LIKE BOX K - WRONG CAMERA?`: it clearly matches the reference of
  another box. Two boxes that show each other's camera are reported as swapped;
  one camera shown in two boxes is reported as used twice. Exit code 1. Put the
  cameras right in the recording program before recording.
* `cannot confirm`: no clear match (strip covered, mark changed, box far off
  target, or two marks too alike). This is not a wrong camera, only no proof of
  the right one, and does not change the exit code. It never guesses.

`--no-identity` leaves this part out. Without saved references the part says so
and checks nothing.

What is compared is the grey picture of the strip with slow shading (light,
exposure) and pixel noise filtered out, searched within 8 px of where the
crosshair puts it. Measured on stills of two recording PCs: a box against its
own reference half an hour later 0.99-1.00, after a 3 % zoom change at least
0.92 in all but one case (0.73, reported as cannot confirm); against the
reference of another box at most 0.76.

## Recordings sent from a recording PC

A recording PC that sends recordings to the shared drive (see
[SENDING_RECORDINGS.md](SENDING_RECORDINGS.md)) applies the **same check with
the same settings**. A failed recording is still sent -- it documents what
happened that day -- and is listed there as a recording issue. The pipeline
then sets it aside as above.

## If a recording was set aside by mistake

1. Move the recording from `Processing/Review/_Problematic` back into
   `Unanalyzed/Multi-Animal`.
2. Move its `.recording_issue.json` file out of `_Problematic` into an archive
   folder (keep it; never delete records).
3. If the automatic check was wrong, lower the setting that caught it first,
   because the recording is checked again when it is picked up.

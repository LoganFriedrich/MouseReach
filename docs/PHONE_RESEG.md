# Phone re-segmentation window

`mousereach-phone-reseg` sets a video's segment boundaries from a phone: a
desktop window on the processing machine, reached over Remote Desktop under
your own login, like the [phone triage window](PHONE_TRIAGE.md). Without the
installed command, double-click `deploy/MouseReach-Phone-Reseg.bat` (it runs
`python -m mousereach.review.phone_reseg.window`). Options: `--group NAME` and
the group shortcuts, `--windowed`, `--pending-dir`; `--help` lists them.

**A boundary is the frame where the centre of the dark wall is on the middle of
the slit.** A full video has 21.

It works on the same queue, the same unfinished draft and the same save as the
desktop segmentation fixer, and claims the open video the same way, so a video
open on the phone is not handed to a desktop window.

## The screen

- **Re-seg | Progress**, **Group** (which videos are offered), **Close**.
- **Video**: pinch, the wheel or + / - to zoom, drag to move, "1x" to reset;
  zoom is remembered for upright and sideways. The thin line is the slit middle
  (from the video's pose file; no pose, no line). A green triangle means the
  frame on screen is a boundary.
- **Status**: which boundary, the frame, the time since the last one (red when
  this boundary's spacing is odd), the video's name, "saved".
- **Numbered pills**: green = called or placed by a person; grey = the
  algorithm's, not judged; hollow = missing; red outline = odd spacing. Tap one
  to go there.

## The buttons

| Button | What it does |
|---|---|
| -100 -10 -1 +1 +10 +100 | Step; hold to repeat |
| << slow, Stop, slow >> | Play backward or forward at 0.25x |
| BOUNDARY HERE | The wall is on the slit middle now: moves the boundary close by, else adds one; then goes to just before the next expected one. A second tap within 400 ms is ignored |
| Back to last boundary | To the boundary before this frame |
| Next boundary | To the next one, or just before where it is expected |
| This one is right | Shown on an algorithm boundary not yet judged: accepts it and goes on |
| Remove this one | Removes the boundary at or close to this frame |
| Undo | Takes back the last change and returns to where it was made |
| Clear all boundaries | Removes them all, after asking; Undo brings them back |
| Notes | A note kept with the video |
| Problem with this video | Unusable, started late, ended early, missing or only some segments |
| Skip | Leaves the video as it is and opens the next |
| Save | Saves as the fixer does, then opens the next video |

Every change is written at once to the unfinished draft, so a dropped
connection loses nothing. **Save** is refused, with the reason, while a
boundary is not judged. With fewer than 21 boundaries it asks "That is all
there is" or "Save as unfinished, finish later".

A filming problem other than "unusable" is also suggested on the other videos
of the same recording that are still in a review queue. Setting several videos
of a recording aside as unusable is done at the desktop, which shows them.

The window closes after 30 minutes without use, with a warning in the tab
title, and lets the video go.

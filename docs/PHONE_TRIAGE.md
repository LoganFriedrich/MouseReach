# Phone triage window

Describes: `src/mousereach/review/phone_triage/` (the window, the reviewer's
walk through the queue, the frame pictures, the Progress tab),
`deploy/MouseReach-Phone-Triage.bat`, and
`src/mousereach/review/triage_answers.py`, the code it shares with the
desktop Triage Review window.

A phone-shaped desktop window for answering triage pellets. It is meant to be
used from a phone through Remote Desktop: the reviewer connects to the
machine under their own account (for example with Microsoft's Windows App),
starts the window like any other MouseReach tool, and it fills the screen
above the taskbar (frameless, the size of the screen's free area), so it takes
the session's screen, which is the phone's, and the bottom row is never under
the taskbar. Answers are saved
under the login that runs the window. Nothing listens on the network; there
is no server, port or password beyond the Remote Desktop login itself.

It reads the same triage queue as the desktop window, asks the same pellets
in the same order and saves answers with the window's own save code, so an
answer given on the phone is the same file as one given at the desk.
Boundaries are set in the phone re-segmentation window
([PHONE_RESEG.md](PHONE_RESEG.md)); "Resegment" here sends the video to that
queue. Deep review is not offered on the phone.

---

## Starting it

In a console where the MouseReach conda environment is activated:

```
mousereach-phone-triage [--pending-dir <triage queue>] [--windowed]
                        [--group <name> | the queue's group shortcuts]
```

`--pending-dir` defaults to the configured triage queue; the group options are
the review window's (`queue_groups`). Started without one (as from the
desktop shortcut), the window first asks which videos: "All videos" (every
video in the lab's order, as without the option; also what Cancel gives), one
of the group shortcuts the command line offers, or any other name `--group`
takes, typed; a name with no video in the queue is refused with the command
line's message. The "Group: ..." button beside Close, on both tabs, switches
later: the open video is let go and the next comes from the new group.
`--windowed` opens a phone-sized window
instead (for a desk); F11 switches true full screen on and off.
`python -m mousereach.review.phone_triage` takes the same options.

`deploy/MouseReach-Phone-Triage.bat` does the same from a double-click: it
activates the environment (`MOUSEREACH_ENV`, a name or folder, default
`mousereach`; conda on the PATH or in a usual install folder) and runs
`mousereach-phone-triage` in a visible console, passing on any options. To
install, copy it (or a shortcut to it) to the reviewer's desktop.

Text size follows the session's display scale; if the window looks too small
on the phone, raise the Remote Desktop client's display scaling.

---

## What the reviewer sees

Two tabs, **Triage** and **Progress**, and the Group and Close buttons. The look is the review tools' own: napari's dark
stylesheet, with larger buttons and text on top of it for a phone screen.

Triage, portrait: the video on top, then "Segment k" in large type (the
desktop window's word for the tray position, the number to look at for a
segmentation problem), its frames and the frame on screen in smaller type,
the video's name small at the right of that line, and below it the
algorithm's suggestion: "Algorithm's pick: ..." with its outcome call and the
reach it names, or "Algorithm gave up: you decide" when it made no outcome call.
A reach it did not name is called what it is: "starts on reach N", nearest the
interaction, the last before the pellet left the pillar, or a starting point only.
When a checker's suggestion is on file for the pellet, a second line says
"Suggested by checker (3 of 3): ..." and the window starts on it: the
suggested outcome is picked and the suggested reach is marked, tagged
"suggested by checker" in the reach list. It is not an answer until
"Save + Next" (docs/REVIEW_TOOLS.md, "A checker's suggestion").
An earlier answer (one given before a re-cut) is not spelled out on screen: an
"Earlier answer (tap)" line shows its details in a popup.
In portrait everything needed to answer a pellet fits on one screen without
scrolling; only the reach list scrolls. The buttons stay at a touch minimum
(70 px tall; Save + Next 1.6 times that) and the video takes all the height
the controls leave. The split is fitted again whenever a pellet opens (the
algorithm line differs), and if the controls would still not fit, the video
gets smaller, never the controls.
Text and rows grow with the window's width so they read on a phone. A thin,
finger-wide divider
between the video and the controls is dragged (finger or mouse) to shrink the
video; the controls never get less room than they need. The split is kept per
shape (portrait, landscape) in `~/.mousereach/phone_triage_layout.json` of the
login that runs the window, so the next session opens the same way; in
portrait a saved split can only make the video smaller than the full fit.
With nothing saved, the video takes everything the controls leave. The zoom
and pan last used are kept the same way (per shape, as zoom plus the picture
point at the centre) and applied to every new pellet and video; with nothing
saved the view opens at 4.7x on the pillar row low in the frame.

Below the video and the segment line, two columns, laid out for a phone held
in the right hand: the reach list on the left, and every button on the right
in a grid of two columns of buttons, grouped by kind with a divider line
between groups (no headings, so the height goes to the video), top to bottom
from least to most used, so the outcome buttons and "Save + Next" sit lowest,
under the thumb.

- Video: Play (shows Pause while playing; tap again to pause; always plays
  at 0.25x, the desktop window's slowest speed, by its rule: one frame every
  1000 / (fps x 0.25) ms), -100, -1, +1;
- Reach: "This one did it", "+", "Start here", "End here" (below);
- answering that nothing did it (the "Untouched" outcome, or the "No reach"
  row of the reach list) pauses the video and jumps to the frame an untouched
  call opens on, shortly before the segment's end, to check that the pellet is
  still on the pillar;
- the reach list (left column): "No reach" and every detected reach in the pellet's frames,
  each marked "nearest interaction" or "ruled out as miss" as in the desktop
  picker, at least three rows high and scrolled by dragging a finger. A pellet opens with the likely reach selected (the reviewer's earlier answer, else a checker's suggestion, else the algorithm's causal reach, else the candidate nearest the interaction, else the last candidate before the pellet left the pillar when the pose shows that, else the first candidate) and the video 2 frames before that reach's start; tapping a reach selects it and jumps to the same place, 2 frames before its start, as the desktop window does; "This one
  did it" names it as the causal reach. "DID IT" is only ever what the reviewer
  said: until then the reach the pellet opened on reads "Algorithm's pick",
  "earlier answer" or "starting point only", and the frames line says "Not picked
  yet: saves A to B unless you change it" where nobody has named one (saving
  without a tap still records that reach, as before); double-tapping a reach (a mouse
  double-click through Remote Desktop) does the same, and double-tapping the
  reach marked "DID IT" unmarks it (no reach named), with the button's rules
  (nothing on the "No reach" row or while the outcome takes no reach); "Start here" / "End here" set the
  causal reach's first or last frame to the frame on screen; "+" adds a reach
  the detector missed, starting at the frame on screen;
- Outcome: the window's choices (untouched, displaced in the
  scoring area, displaced outside, retrieved, abnormal), two to a row, with
  the notes box (stored in the pellet's `notes` field, as the window's Notes
  box) in the free cell beside abnormal. Untouched clears the reach, as in
  the window;
- last row: "Resegment" on the left and "Save + Next", the tall button, on
  the right at the very bottom.

Landscape: the video on the left at the window's full height, the same
controls in a strip on the right. The layout follows the window: resizing it
or rotating the phone (the Remote Desktop session takes the phone's screen
size and turns with it) switches between portrait and landscape at once.
Anything that still scrolls (the reach list, the controls in a very short
window) scrolls by dragging with a finger or the mouse, with a wide scrollbar
as a spare.

On the video only: pinch (where the session passes touch gestures) or the
mouse wheel to zoom, up to 8x; one finger or the mouse drags the picture
while zoomed; double-tap resets. Remote Desktop may pass a single pointer
only, so the round buttons over the video do the same: "+" and "-" zoom about
the centre and the third shows the zoom level and resets it. A zoomed picture
is kept inside the video area.

"Save + Next" with no outcome picked asks first and, if confirmed, saves the
pellet as left open (it stays in the queue), as the window does. An answer the
window would question ("Check your answer", when the algorithm and the tray
sheet both disagree) asks the same question with "Take another look" and
"Keep my answer". An answer the window refuses (a reach outside the pellet) is
refused with the window's words and nothing is saved.

"Resegment" is the desktop triage window's "Escalate: bad
segmentation -> re-segmentation", by the desktop's own functions. It first
asks "Are you sure?" with large Yes and Cancel buttons (it sits beside Save +
Next, where a stray tap is easy); Cancel, or closing the question, does
nothing. On Yes, what is
picked on screen (an outcome, or a note) is saved first, as the desktop saves
before it moves, and "Take another look" stops it with nothing moved; the
watcher database is opened as the desktop opens it
(`CausalReviewWidget._watcher_db_for_move`), the video file is let go, and
`review_gate.escalate_to_deep_review` moves the whole video to the
re-segmentation queue with the reason "reviewer escalated from triage: bad
segmentation -- <notes>". Answers already saved travel with the video. It
asks no extra question, as the desktop asks none; the desktop's message is
shown and the next video opens.

---

## Progress tab

What tab 1 of the pipeline dashboard shows, laid out for the phone: the
project and cohort choices, the table of where the videos are, its note line,
and, when the lab's settings name a focus list, tab 1's always-visible focus
box (what of the list waits for triage and for resegmentation, in pellets and
videos) and its tick box "Table below: only <label>"; ticked, the table shows
pellets and videos for the listed sessions, as on tab 1.

Nothing is counted here. The tab opens with the dashboard's saved count (the
same `dashboard_counts.json` tab 1 reads, through `summary.load_counts`), so
it is instant, and says when that count was made. "Refresh counts" runs the
dashboard's own count (`summary.recount`: the folder scan, the sheets, the
focus list and its open pellets, saved to the same file, which tab 1 then
also shows) on a background thread; triage stays usable meanwhile. Where the
processing machine runs `mousereach-dashboard-recount` on a schedule
(docs/REVIEW_TOOLS.md, "The last count is kept"), the saved count is at most
as old as that schedule's interval without anyone pressing the button.

---

## Same queue, same question, same file

The window never decides an answer itself. `triage_answers.py` holds the
Qt-free code the desktop window used to keep inside its widget, and both call
it through the reviewer's walk (`session.TriageSession`):

| Step | Function |
|---|---|
| Next video: the queue folder's bundles, the lab's priority order and a random draw inside the group | `pick_by_priority` (reads `priority_order.json` through `load_lab_policy`) |
| Whether a bundle is handed to a person | `triage_bundle_eligible` (manifest, not superseded by deep review, not held for segmentation, has triage, not answered or ground-truthed) |
| The pellets asked and their order, answers already saved | `build_segment_list`, `restore_saved_review`, `open_pellets` |
| The question, the reach candidates, the default reach and outcome | `candidate_reach_ids` (same pose file), `segment_triage`, `reach_choices`, `outcome_default` |
| The frame the pellet opens on, and a chosen reach is shown at | `opening_frame`, `reach_view_frame` (`REACH_RUN_UP`, 2 frames before the reach) |
| The frame an answer that nothing did it jumps to | `untouched_frame` (`opening_frame`'s untouched case) |
| The record | `triage_record` |
| The checks | `answer_check`, `double_check`, `keep_answer` |
| The save (bundle copy, durable copy, corpus index) | `write_review` |

The video's review is saved after every answer (the window's "Save"). The
reviewer name is the login the window runs under (`USERNAME`), and the time is
the save's, exactly as in the desktop window.

`tests/test_phone_answer_equals_desktop_answer.py` answers one bundle twice,
once in the desktop window and once by pressing the phone window's buttons
(both offscreen), from the same starting copy with the clock and login fixed,
and compares every file written byte for byte: the bundle's review file, the
durable copy and the corpus index. It covers a picked reach, a corrected start
and end, untouched, and an outcome left open.

---

## Exact frames

Each frame is decoded by number with the desktop window's own reader
(`video_frames.LazyVideo`) and kept as a JPEG picture (`frames.FrameSource`)
while the video is open, so the frame number on screen names exactly the
picture shown: stepping, jumping to a reach and "Start here" land on that
frame. The pellet's frames are decoded in the background as soon as it opens;
Play shows them in order, one frame at a time at 0.25x. Only frames inside the
pellet on screen are shown.

---

## The lock against the desktop window

The window claims the video it has open with the desktop window's own claim
(`review_claims`: a marker in the review root's `.review_claims` folder,
created exclusively, with this process's identity). A desktop window skips a
video the phone window has open, and the phone window skips one a desktop
window has open. Before every save it claims again; if a desktop window took
the video meanwhile (after the phone sat idle past the claim's idle limit),
the answer is refused and nothing is saved (closing the window lets it go). While
the reviewer looks at a pellet the claim is kept in use, at most once a
minute, so a long look without a save does not let it go idle. And if the
bundle's review file changed since the window read or last wrote it, the
answer is refused rather than written over someone else's answers. A bundle
that left the queue while open gives the window's "[NOT SAVED IN THE QUEUE]"
message. Closing the window lets the video go.

After 30 minutes without use (no touch, click or key, no frames playing and no
count running) the window closes, as the lab's tools do when unused; the
Triage tab's title warns from five minutes before. Choices not yet saved on
the pellet on screen are lost then; saved answers are kept.

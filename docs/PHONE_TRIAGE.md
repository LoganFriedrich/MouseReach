# Phone triage page

Describes: `src/mousereach/review/phone_triage/` (the server, the page, the
reviewer's walk through the queue, the frame pictures) and
`src/mousereach/review/triage_answers.py`, the code it shares with the
desktop Triage Review window.

A small web server that lets a reviewer answer triage pellets from a phone's
browser. It reads the same triage queue as the desktop window, asks the same
pellets in the same order and saves answers with the window's own save code,
so an answer given on the phone is the same file as one given at the desk.
Re-segmentation and deep review are not offered here; a pellet that needs
them is left for the desktop.

---

## What the reviewer sees

Portrait: the video on top, then the frame number, "Pellet n of N", the
segment's frames and the algorithm's suggestion (its outcome call and the
reach it names, or the reach nearest the interaction when it named none).
Below that:

- step buttons: -10, -1, Play/Pause, +1, +10;
- the reach list: "No reach" and every detected reach in the pellet's frames,
  each marked "nearest interaction" or "ruled out as miss" as in the desktop
  picker. Tapping a reach jumps to its first frame and selects it; "This one
  did it" names it as the causal reach; "Start here" / "End here" set the
  causal reach's first or last frame to the frame on screen; "+" adds a reach
  the detector missed, starting at the frame on screen;
- the outcome buttons: the window's choices (untouched, displaced in the
  scoring area, displaced outside, retrieved, abnormal). Untouched clears the
  reach, as in the window;
- notes (stored in the pellet's `notes` field, as the window's Notes box);
- "Needs desktop" and "Save + Next" (always visible at the bottom).

Landscape: the video fills the screen's height and the same controls sit in a
strip beside it.

On the video only: pinch to zoom (up to 8x), drag to move while zoomed,
double-tap to reset. The rest of the page does not zoom.

"Save + Next" with no outcome picked asks first and, if confirmed, saves the
pellet as left open (it stays in the queue), as the window does. An answer the
window would question ("Check your answer", when the algorithm and the tray
sheet both disagree) shows the same text with "Take another look" and "Keep my
answer". An answer the window refuses (a reach outside the pellet) is refused
with the window's words and nothing is saved.

"Needs desktop" saves nothing for the pellet and goes to the next one: the
pellet stays open and the video stays in the triage queue for a desktop
reviewer.

---

## Same queue, same question, same file

The server never decides an answer itself. `triage_answers.py` holds the
Qt-free code the window used to keep inside its widget, and both call it:

| Step | Function |
|---|---|
| Next video: the queue folder's bundles, the lab's priority order and a random draw inside the group | `pick_by_priority` (reads `priority_order.json` through `load_lab_policy`) |
| Whether a bundle is handed to a person | `triage_bundle_eligible` (manifest, not superseded by deep review, not held for segmentation, has triage, not answered or ground-truthed) |
| The pellets asked and their order, answers already saved | `build_segment_list`, `restore_saved_review`, `open_pellets` |
| The question, the reach candidates, the default reach and outcome | `candidate_reach_ids` (same pose file), `segment_triage`, `reach_choices`, `outcome_default` |
| The frame the pellet opens on | `opening_frame` |
| The record | `triage_record` |
| The checks | `answer_check`, `double_check`, `keep_answer` |
| The save (bundle copy, durable copy, corpus index) | `write_review` |

The phone saves the video's review after every answer (the window's "Save").
The reviewer name is the login the server runs under (`USERNAME`), and the
time is the save's, exactly as in the window.

`tests/test_phone_answer_equals_desktop_answer.py` answers one bundle twice,
once in the real window (offscreen) and once on the phone session, from the
same starting copy with the clock and login fixed, and compares every file
written byte for byte: the bundle's review file, the durable copy and the
corpus index. It covers a picked reach, a corrected start and end, untouched,
and an outcome left open.

---

## Exact frames: pictures, not a clip

The page shows each frame as a JPEG picture made on the server
(`frames.FrameSource`, decoded with the window's own reader,
`video_frames.LazyVideo`), addressed by frame number: `/frame/<n>.jpg`.
A browser's video element seeks by time and rounds differently on each
browser, so even an all-intra clip cannot promise that "+1" lands on the next
frame. A numbered picture is that frame. Pictures of the pellet's frames are
made in the background as soon as the pellet opens (about 25 kB each at the
lab's video size); the page loads the frames around the one shown ahead of
time, and Play shows them in order at the video's frame rate. Only frames
inside the pellet on screen are served.

---

## The lock against the desktop window

The server claims the video it has open with the window's own claim
(`review_claims`: a marker in the review root's `.review_claims` folder,
created exclusively, with this process's identity). A desktop window skips a
video the phone has open, and the phone skips one a window has open. Before
every save the server claims again; if a window took the video meanwhile
(after the phone sat idle past the claim's idle limit), the answer is refused,
nothing is saved, and "Needs desktop" moves on.

After 30 minutes with no request the server lets the video go (claim, open
file and pictures), as the lab's tools close when unused; the server itself
keeps running and picks a video again at the next request.

---

## Security

- One password. It is never written into the code, the docs or any lab file:
  the server reads it at start from the environment variable
  `MOUSEREACH_PHONE_TRIAGE_PASSWORD`, or from a file named by `--password-file`
  or `MOUSEREACH_PHONE_TRIAGE_PASSWORD_FILE`. A password file inside the code
  folder is refused. Without a password the server does not start.
- A correct password gives the browser a random session cookie (HttpOnly,
  SameSite=Strict, and Secure over HTTPS), held in the server's memory only and
  valid 12 hours; "log out" ends it. Wrong passwords are answered after a
  second, and ten from one address within ten minutes lock that address out for
  the rest of the ten minutes.
- Answers are posted as JSON with a header (`X-Phone-Triage: 1`) another
  site's page cannot send. Nothing but the login page is served without the
  session cookie.
- It listens on `127.0.0.1` (this machine only) unless `--host` says
  otherwise. With `--cert` and `--key` (PEM files) it speaks HTTPS.

---

## Running it

```
python -m mousereach.review.phone_triage [--pending-dir <triage queue>] [--host 127.0.0.1] [--port 8765]
                                         [--password-file <file outside the code>] [--cert <pem> --key <pem>]
                                         [--group <name> | the queue's group shortcuts]
```

`--pending-dir` defaults to the configured triage queue. The group options are
the review window's (`queue_groups`). On the processing server run it at Idle
priority through the lab's core-limit wrapper.

## Putting it on the network

Not done by the tool or its tests; each step is a decision for the lab:

1. Choose the password and put it in the environment variable or a file
   outside the code folder, readable only by the account that runs the server.
2. Run the server under the login whose name should appear as the reviewer
   (the save records `USERNAME`, as the window does).
3. Choose the address it listens on (`--host`) and open that port in the
   machine's firewall to the networks that should reach it (for example the
   institution's VPN range only).
4. Decide on HTTPS: a certificate for the machine's name (`--cert`, `--key`).
   Without it the password and the answers cross the network unencrypted
   inside the VPN.
5. Decide how it keeps running (a scheduled task at logon, or a service) and
   who restarts it.

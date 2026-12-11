# Phone triage page

Describes: `src/mousereach/review/phone_triage/` (the server, the page, the
reviewer's walk through the queue, the frame pictures, the password and its
first-time setup, the launcher) and
`src/mousereach/review/triage_answers.py`, the code it shares with the
desktop Triage Review window.

A small web server that lets a reviewer answer triage pellets from a phone.
The default route keeps it off the network: the server listens on this
machine only, and the reviewer reaches the machine from the phone with
Remote Desktop and uses the page in a browser there (see "The Remote Desktop
route"). It reads the same triage queue as the desktop window, asks the same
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

On the video only: pinch or the mouse wheel to zoom (up to 8x), drag to move
while zoomed, double-tap to reset. Where two-finger pinch does not reach the
browser (Remote Desktop can pass a single pointer only), the round buttons
over the video do the same: "+" and "-" zoom about the centre, one finger (or
the mouse) drags the zoomed picture, and the third button shows the zoom
level and resets it. The rest of the page does not zoom.

The layout follows the window: resizing it or rotating the phone (a Remote
Desktop session takes the phone's screen size and turns with it) switches
between portrait and landscape at once, and a zoomed picture is kept inside
the video area.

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
nothing is saved, and "Needs desktop" moves on. While the reviewer looks at a
pellet (pictures, reloads) the claim is kept in use, at most once a minute,
so a long look without a save does not let it go idle. And if the bundle's
review file changed since the phone read or last wrote it, the answer is
refused rather than written over someone else's answers. A bundle that left
the queue while open gives the window's "[NOT SAVED IN THE QUEUE]" message.

After 30 minutes with no answer the server lets the video go (claim, open
file and pictures). After 30 minutes with no request at all the server
closes, as the lab's tools do when unused (`--idle-exit-minutes`, 0 keeps it
running); the page warns five minutes before, and stepping or playing frames
counts as use. Choices not yet saved on the pellet on screen are lost then;
saved answers are kept. The launcher starts it again.

---

## Security

- One password. It is never written into the code, the docs or any lab file.
  The server takes, in this order: the environment variable
  `MOUSEREACH_PHONE_TRIAGE_PASSWORD`; a file named by `--password-file` or
  `MOUSEREACH_PHONE_TRIAGE_PASSWORD_FILE` (refused inside the code folder);
  else the password chosen on the page's setup screen, stored only as a salted
  PBKDF2-SHA256 hash in `password.json` in the settings folder
  (`~/.mousereach/phone_triage` of the account that runs the server, or
  `--state-dir`; a settings folder inside the code folder is refused).
- First-time setup, when none of these exists: the server makes a random
  one-time setup code (twelve characters), valid one hour and for one use,
  and writes it only to `setup_code.txt` in the settings folder. It is never
  printed or logged; the console says only where the file is. Whoever can
  read that file (the account itself, or an administrator) reads the code out
  to the reviewer. The page's first screen asks for the code and the new
  password twice (at least 8 characters). The right code stores the hash,
  deletes the file and logs the reviewer in; the code is then dead. An expired
  code is refused and its file deleted, and a new one is made the next time
  the setup screen is shown. Wrong codes count toward the same lockout as
  wrong passwords. To choose a new password later, delete `password.json`
  and open the page: a new setup code is made.
- A correct password gives the browser a random session cookie (HttpOnly,
  SameSite=Strict, and Secure over HTTPS), held in the server's memory only and
  valid 12 hours; "log out" ends it. Wrong passwords are answered after a
  second, and ten attempts from one address within ten minutes lock that
  address out for the rest of the ten minutes. Each attempt is counted before
  it is checked, in one step, so guesses sent in parallel cannot get past ten.
- Answers are posted as JSON with a header (`X-Phone-Triage: 1`) another
  site's page cannot send. Nothing but the login page is served without the
  session cookie.
- It listens on `127.0.0.1` (this machine only) unless `--host` says
  otherwise. With `--cert` and `--key` (PEM files) it speaks HTTPS.

---

## The Remote Desktop route (default)

The reviewer connects from the phone to the machine with a Remote Desktop
client (for example Microsoft's Windows App) under their own account, and
opens the page there. Nothing listens on the network beyond Remote Desktop
itself: the server stays on `127.0.0.1`, and no port or firewall rule is
added.

One command does the rest. Like the other tools, it is typed in a console
where the MouseReach conda environment is activated:

```
mousereach-phone-triage [--port 8765] [--state-dir <folder>] [--wrapper <command>]
                        [--no-browser] [server options such as --pending-dir, --group]
```

`mousereach-phone-triage` is the launcher's `main` (the console entry point in
`pyproject.toml`); `python -m mousereach.review.phone_triage.launcher` takes
the same options. With no options it starts the server if needed and opens the
page.

- It asks `http://127.0.0.1:<port>/ping` with a random challenge whether
  the account's own server is already running: the server answers with an
  HMAC of the challenge made with the account's token (`instance_token` in
  the settings folder; the token itself is never sent). If something else
  holds the port (another program, another account's server), it says so and
  opens nothing. If nothing listens, it starts the server detached, under the account that ran the
  launcher, at Idle priority, with its output in `server.log` in the settings
  folder. When a core-limit wrapper is configured (`--wrapper`, the
  environment variable `MOUSEREACH_CORE_LIMIT_WRAPPER`, or the setting
  `core_limit_wrapper` in the user's or the lab's settings file: a command
  that takes `--run -- <command>`), the server is started through it; without
  one, the launcher asks Windows for Idle priority itself. A wrapper that is
  named but missing is an error, not a quiet start on every core.
- Then it opens the page in Microsoft Edge as an app window (no address bar),
  full screen, so it fills the session's screen at whatever resolution the
  session has: the phone's, when Remote Desktop connects from the phone. Edge
  runs with its own profile in the settings folder (`edge-profile`), which
  keeps the page's login there. F11 leaves full screen.
- `--host` is refused: the launcher keeps the server on this machine.
- `mousereach-phone-triage --install-shortcut` is
  the install step: it puts a "Phone Triage" shortcut that runs the launcher
  on the desktop of the account that runs it (other options given with it
  are kept in the shortcut). Nothing else creates the shortcut.

Text size follows the session's display scale; if the page looks too small
on the phone, raise the Remote Desktop client's display scaling (or the
session's), not the page.

## Running the server alone

```
python -m mousereach.review.phone_triage [--pending-dir <triage queue>] [--host 127.0.0.1] [--port 8765]
                                         [--password-file <file outside the code>] [--state-dir <folder>]
                                         [--idle-exit-minutes 30] [--cert <pem> --key <pem>]
                                         [--group <name> | the queue's group shortcuts]
```

`--pending-dir` defaults to the configured triage queue. The group options are
the review window's (`queue_groups`). On a shared processing machine run it at
Idle priority through the lab's core-limit wrapper (the launcher does).

## Putting it on the network (not the default)

The Remote Desktop route needs none of this. Serving the page to phones
directly is not done by the tool or its tests; each step is a decision for the
lab:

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

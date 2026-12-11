"""Phone triage page: answer triage pellets from a phone's browser.

A small server reads the same triage queue as the desktop review window, in
the same order (the lab's priority_order.json through load_lab_policy), shows
one open pellet at a time with its frames as exact pictures, and saves each
answer through the desktop window's own code (review/triage_answers.py), so a
phone answer is indistinguishable from a desktop one.

- session.py   -- the reviewer's walk through the queue (no web, no Qt)
- frames.py    -- a pellet's frames as JPEG pictures, by frame number
- page.py      -- the web page (portrait and landscape)
- server.py    -- the password-protected web server and its command line

Run: ``python -m mousereach.review.phone_triage --help``. By default it
listens on this machine only (127.0.0.1); making it reachable from other
machines is a deliberate, separate step (docs/PHONE_TRIAGE.md).
"""

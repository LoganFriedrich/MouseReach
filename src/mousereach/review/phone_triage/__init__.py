"""Phone triage window: answer triage pellets in a phone-shaped window.

Run ``mousereach-phone-triage`` (or ``python -m mousereach.review.phone_triage``)
after activating the MouseReach environment; the window opens full screen as
whoever ran it, which over Remote Desktop from a phone is the phone's screen.
It reads the same triage queue as the desktop review window, in the same
order, shows one open pellet at a time with exact frames, and saves each
answer through the desktop window's own code (review/triage_answers.py), so
an answer given here is indistinguishable from a desktop one.

- session.py   -- the reviewer's walk through the queue (no Qt)
- frames.py    -- a pellet's frames as pictures, by frame number
- window.py    -- the window: the Triage tab and its command line
- progress.py  -- the Progress tab: the pipeline dashboard's tab 1
"""

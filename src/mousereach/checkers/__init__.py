"""Blind AI checkers for the triage queue, run by MouseReach itself (the command ``mousereach-checkers``).

WHAT IT IS
    Open triage segments are shown, in batches of 8 with 8 hidden test pellets (controls: segments a person answered, pictured by the same
    code, unmarked), to three independent checkers that see pictures and nothing else and may ask for any further frames ("look"). A batch
    counts only if all three have every control right; a segment is answered when all three agree. Segments of a passed batch they disagree on
    go to two stronger checkers with controls of their own. Answers are handed to the checker-answers writer, which stores them as DECIDED BY
    CHECKERS, never as a person's answer. This package never writes a review record and never writes into a queue bundle.

WHO RUNS IT
    No agent session: one command, under the lab's own API key, on a schedule if the lab wants. Any model that can see pictures and call a
    tool can be plugged in through providers/ (one file and one registry line); a model may answer only after it passed the qualification gate
    on controls for exactly this provider, model and prompt hash.

MODULES
    cli          plan | estimate | run | qualify | report
    settings     the lab settings section "checkers", read strictly
    queue        open segments in the queue's order      pictures   the one renderer (items and looks)
    controls     the pool of person-answered segments     prompts    rules, briefs, tool definitions, prompt hash
    scoring      the rule (pure)                          conversation  one checker, one batch, one tool loop
    runner       the only loop                            state      lock, batch states, atomic files
    cost         prices, caps, ledger, estimate           qualification  the gate, its record, its lapse
    audit, alarm, writer, providers/

ASCII-only text (it is printed on Windows consoles).
"""
VERSION = "1.0.0"

EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_CAP, EXIT_WRITER = 0, 1, 2, 3, 4

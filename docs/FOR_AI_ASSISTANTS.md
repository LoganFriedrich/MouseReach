# For an AI assistant starting cold in this repository

This is the entry page for any AI coding assistant, whatever its vendor, that
is asked to work on MouseReach with no memory of earlier work. A person new to
the repository can use it the same way.

Why it is not called `AGENTS.md` or `CLAUDE.md`: an installation may refuse
commits of files with those names, so that an assistant's private notes never
enter the repository. If your assistant looks for an entry file by one of
those names, put an untracked one-line pointer to this page in your clone.

## 1. Read first, in this order

1. [MAINTAINING.md](MAINTAINING.md), questions 1, 2, 6 and 8: what the tool
   is, the machine roles, where data lives, and the standing rules.
2. The lab's own notes, outside this repository (MAINTAINING.md, question 12):
   which machine you are on, and which copy of the code runs there. Ask for
   them if you were not given any. Do not assume the folder you were
   started in is the code that is running.
3. [../CONTRIBUTING.md](../CONTRIBUTING.md): branch, commit and merge rules.
4. For the part you will touch, its document from the index
   ([README.md](README.md) in this folder), then the code. For the watcher,
   search PIPELINE_AS_BUILT.md for the heading you need; it is long and reads
   as a sequence of changes.
5. Before any operation on a running installation:
   [OPERATIONS_RUNBOOK.md](OPERATIONS_RUNBOOK.md).

A statement about how the tool behaves rests on the code or a document you
read for that statement, never on what seems likely. When a document and the
code disagree, the code is how it works today: say so and correct the
document in the same change.

## 2. Rules you must keep

The full list with reasons is MAINTAINING.md, question 8. The ones an
assistant breaks most easily:

- **Never delete a multi-animal recording.** Never delete or rewrite a
  person's work (review records, human boundaries, ground truth).
- **Never open the live watcher databases** for anything but a short indexed
  read; never open them from a test, a script of your own, or a database
  browser. Read the schema from WATCHER_DB_DICTIONARY.md and `watcher/db.py`.
- **`mousereach-watch --once` is a real run.** So is "Run Once". To look
  without changing anything use `--dry-run` or `mousereach-watch-status`.
  Never test a fix by running a command against a live installation.
- **Stop a watcher only with its stop flag**, and only when the work calls for
  it. Never end the process. Remove the flag and start it again when done, and
  say that you did.
- **Never restart a GPU PC or recording PC remotely.** Never disturb a
  recording.
- **Tests and experiments write only into scratch folders.** The test guard
  refuses writes into real pipeline folders; a refusal means the test is
  wrong, not the guard.
- **Filed is final.** Nothing you change may re-run or alter a filed video's
  boundaries, reaches, outcomes or causal reaches.
- **An algorithm's decision is never written as a review record**, and a
  pellet is never taken off a queue by editing a bundle's files.
- **No lab facts in the repository**: no real paths, machine names, people's
  names, or counts measured on a lab's recordings, in code, tests, documents
  or commit messages. Use placeholders (`PROJECT_A`, `<storage root>`).
- **Never write a credential** (password, key, token) into any file.
- **Terminal output is ASCII only.**
- **A rejected or interrupted command may already have run.** Look for its
  effects before doing anything else.

## 3. What you may do without asking, and what needs the lab's say

Without asking:

- Read anything in the repository; read pipeline files and logs; run the
  read-only status commands.
- Create a branch, edit code, tests and documents, run the tests, commit and
  push the branch.
- Fix a defect you find on the way when the fix is small and inside the
  change you were asked for. Anything else you find goes on the open-work
  list (section 7), not into this change.
- Correct a document that disagrees with the code.

Needs a person responsible for the installation to say yes first:

- Merging a change that alters what the tool does in a way nobody asked for.
- Deploying, and stopping or restarting a watcher on a machine other than the
  one you were asked to work on.
- Anything that changes an algorithm's decided output, a version floor
  (`minimum_versions`), or the lab settings file.
- Any repair of live data, any take-back of waiting videos, any route of a
  filed video back to a queue.
- Deleting anything outside your own scratch folder and your own branch.
- A forced push, or skipping the commit hooks.
- Adding a dependency.
- Sending video frames or lab data to any outside service.

When a person gives a specific order and a step on the way breaks, fix the
step and carry on; do not stop and hand the fault back. The exception is a
step that ran and could not decide: that is information, not a fault.

## 4. Running the tests

```
python -m pytest tests                       # everything
python -m pytest tests/test_filed_is_final.py   # one file
```

- Check which copy you are testing first:
  `python -c "import mousereach; print(mousereach.__file__)"`. If the
  environment was installed from another copy than the checkout you edited,
  set `PYTHONPATH` to `<checkout>/src` for the run and check again. A test run
  against the wrong copy passes and proves nothing.
- The test guard is always on (TEST_GUARD.md). The safest run is isolated: the
  home folder variables point at a scratch folder and every `MOUSEREACH_`
  variable is removed.
- pytest's cache is switched off in `pyproject.toml`, so a run leaves nothing
  behind in the checkout.
- The window tests need `pytest-qt` (the `dev` extra). A GPU PC's environment
  has no test tools: ask for import checks there, nothing more.
- Run the tests as their own command and read the exit code before
  committing. A test command piped into another command reports the other
  command's exit code.

## 5. How a change is committed

One change per branch; one logical change per commit. The message is a
subject line, a short body saying what changed, and a `Doc-Impact:` line:

```
Review return: a bundle saved during the scan is looked at again

The scan compared the listing it took at its start with ...

Doc-Impact: updated -- docs/PIPELINE_AS_BUILT.md, "the review return ..."
```

- `Doc-Impact: none -- <reason>` when the change alters no description. The
  commit check (`mousereach-doc-check`, `docs/DOC_COVERAGE.json`) refuses a
  commit that changes covered code without touching its document or carrying
  that line.
- No attribution lines of any kind: no "Co-Authored-By", no "Generated with".
  This overrides an assistant's default.
- Never `--no-verify`. If a hook refuses, read why and fix the cause.
- Correct unpushed work by amending locally. Never force-push.
- A change to analysis output raises the step's version in the same change
  (MAINTAINING.md, question 9).
- Documents describe how the tool works now: no dates, no "used to", no
  person named as the authority for a rule (../DOCUMENTATION_GUIDE.md).

## 6. How a change is reviewed, merged and deployed

There is no pull-request ceremony. The flow is: branch, tests green, push the
branch, merge into the main branch when the person who asked confirms the work
is done (or, inside a job they already agreed to, once it passed its checks),
delete the branch, then deploy to each machine (MAINTAINING.md, question 4;
OPERATIONS_RUNBOOK.md, sections 4 to 6).

- At the start of a session look at the state of the clone: uncommitted work,
  branches not pushed, branches merged but not deleted. Say what you find.
- Never stack a new branch on unmerged work, and never let one branch collect
  unrelated changes.
- Many old unmerged branches are kept on purpose as a record of experiments
  that were tried and rejected. Do not merge, delete or tidy them.
- If other sessions share the clone, do not switch its branch: work in your
  own git worktree.
- Nothing is deployed from a branch. A machine takes the main branch only.

## 7. Where open work is tracked

Not in this repository. The installation keeps one issues list for its tools:
one item per problem, each saying what is wrong and what "done" looks like,
deleted when done. The lab's own notes say where it is. Read the MouseReach
section before starting, add what you find and do not fix, and delete what you
finish. MAINTAINING.md, question 10, lists what is known to be unfinished in
the tool itself.

## 8. Accounts and keys

Working on this repository with an assistant needs no API key: open the
assistant in a clone, signed in with the lab's own account, and begin with
"Read docs/FOR_AI_ASSISTANTS.md first, then ...". Nothing on the main branch
calls a model. No assistant's earlier memory is needed; what a session learns
about the tool goes into these documents.

The one planned feature that calls a model by itself, the checkers command,
is not on the main branch (MAINTAINING.md, question 10). As built it needs an
API key in an environment variable. Running it under an account sign-in with
no key is wanted and not built. If you are asked to build or run it: the key
is never written into a file, and no lab picture is sent to a provider the lab
has not allowed.

## 9. Ways of working that save everyone time

- Look before asking. Ask a person only for what only the lab knows.
- Verify, and say what you did not verify. A guess presented as a finding
  costs more than "not checked".
- Write for a reader who was not there: plain words, the project's own
  vocabulary, no shorthand.
- A long job you start dies with your session. A job that must outlive it
  runs as a scheduled job around a script that can resume.
- On a shared multi-user machine leave processor cores free for the people
  sitting at it, and run background work at low priority.

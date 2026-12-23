# MouseReach documents

## Looking after the tool

| Document | What it covers |
|---|---|
| [MAINTAINING.md](MAINTAINING.md) | Start here: what the tool is, machines and roles, install, deploy and going back, data that must not be deleted, standing rules, changing a step, versions, known problems, settings |
| [OPERATIONS_RUNBOOK.md](OPERATIONS_RUNBOOK.md) | What runs by itself, the health check, starting and stopping a watcher, updating a machine, faults and fixes in order |
| [FOR_AI_ASSISTANTS.md](FOR_AI_ASSISTANTS.md) | For an AI assistant starting cold: what to read, the rules, what it may do unasked, tests, commits |
| [../CONTRIBUTING.md](../CONTRIBUTING.md), [../DOCUMENTATION_GUIDE.md](../DOCUMENTATION_GUIDE.md) | Commit and documentation rules |
| [TEST_GUARD.md](TEST_GUARD.md) | How the tests are kept out of real data |
| [CLI_REFERENCE.md](CLI_REFERENCE.md) | Every command and its help text |

## Installing and using it

| Document | What it covers |
|---|---|
| [../INSTALL.md](../INSTALL.md) | Installing, dependency by dependency |
| [STANDALONE_LAB.md](STANDALONE_LAB.md) | One PC that does everything, from install to spreadsheet |
| [../USER_GUIDE.md](../USER_GUIDE.md), [../QUICKSTART.md](../QUICKSTART.md) | Using the windows |
| [REVIEW_TOOLS.md](REVIEW_TOOLS.md) | Triage and re-segmentation, including the **Bad video, or a segment is missing** button |
| [PHONE_TRIAGE.md](PHONE_TRIAGE.md) | The phone-shaped triage window |
| [PHONE_RESEG.md](PHONE_RESEG.md) | The phone-shaped re-segmentation window |
| [SENDING_RECORDINGS.md](SENDING_RECORDINGS.md), [RECORDING_ISSUES.md](RECORDING_ISSUES.md) | Getting recordings in; recordings that failed |
| [WORK_PRIORITY.md](WORK_PRIORITY.md) | Choosing which videos come first |
| [RESULTS_EXPORT.md](RESULTS_EXPORT.md), [SYNC_TO_DATABASE.md](SYNC_TO_DATABASE.md) | Getting results out |

## How it works inside

| Document | What it covers |
|---|---|
| [PIPELINE_AS_BUILT.md](PIPELINE_AS_BUILT.md) | The pipeline stage by stage; long, search it by heading |
| [ALGO_1_SEGMENTATION.md](ALGO_1_SEGMENTATION.md), [ALGO_2_REACH_DETECTION.md](ALGO_2_REACH_DETECTION.md), [ALGO_3_OUTCOME_CASCADE.md](ALGO_3_OUTCOME_CASCADE.md), [ALGO_4_REACH_ASSIGNMENT.md](ALGO_4_REACH_ASSIGNMENT.md) | The four algorithms |
| [KINEMATICS_FIELDS.md](KINEMATICS_FIELDS.md), [../REACH_KINEMATIC_DATA_DICTIONARY.md](../REACH_KINEMATIC_DATA_DICTIONARY.md) | The measurements |
| [WATCHER_DB_DICTIONARY.md](WATCHER_DB_DICTIONARY.md), [FIELD_AUDIT.md](FIELD_AUDIT.md) | The bookkeeping database; which fields survive into the data |
| [DESIGN_FILESYSTEM_AS_STATE.md](DESIGN_FILESYSTEM_AS_STATE.md) | Why a video's folder is its state |
| [../RECALIBRATION_PLAYBOOK.md](../RECALIBRATION_PLAYBOOK.md) | Re-tuning after a new pose model or rig |

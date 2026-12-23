# MouseReach Installation & Setup Guide

**Tested On:** Windows 10/11 with NVIDIA GPU

---

## Quick Install

```bash
# Create environment
conda create -n mousereach python=3.10
conda activate mousereach

# Install
cd /path/to/MouseReach
pip install -e .
# sqlalchemy (the watcher's coordination database) is part of the plain install.
# The sync extra adds only the file watcher used by mousereach-sync:
#   pip install -e ".[sync]"

# Configure
mousereach-setup
```

Where you put the code and the shared pipeline folder matters because:
1. **Network/Remote Drive Support:** the shared drive can be a remote network location (even accessed through a server)
2. **Multi-Machine Setup:** every machine that takes part (analysis PC, GPU machine) reaches the same shared pipeline folder
3. **Data Organization:** Keeping code and working folders on the same drive simplifies path management
4. **Future Scalability:** Works with mapped drives, UNC paths, and institutional storage systems

**You can install anywhere** (e.g., a local drive for testing). Below, `<shared drive>` stands for whatever drive or share your lab uses. If you use a different location, update the configuration accordingly (see "Part 6: Configure Pipeline Paths").

---

## Quick Install (TL;DR) - Shared Drive Setup

If you just want to get running fast on a shared drive:

```bash
# 1. Copy MouseReach folder to the shared drive
Copy from:  <wherever you're reading this from>\MouseReach\
To:         <shared drive>\MouseReach\  (on target machine)

# 2. Open Anaconda Prompt and run:
cd <shared drive>\MouseReach
install.bat

# 3. Run configuration wizard
mousereach-setup
```

That's it! Then type `mousereach` to launch.

---

## Copying MouseReach to a New Machine

### Example: Install on a Shared Drive

One possible installation location is:

```
<shared drive>\MouseReach\
```

This keeps code, environment, and pipeline folders on the same shared drive.

### What to Copy

Copy the entire `MouseReach` folder to the target machine:

```
From: <shared drive>\MouseReach\  (source machine)
To:   <shared drive>\MouseReach\  (target machine)
```

**Required contents:**
```
MouseReach/
├── src/
│   └── mousereach/           ← Main package (all steps in one place)
│       ├── config.py
│       ├── state.py
│       ├── launcher.py
│       ├── video_prep/  (Step 0)
│       ├── dlc/         (Step 1)
│       ├── segmentation/(Step 2)
│       ├── reach/       (Step 3)
│       ├── outcomes/    (Step 4)
│       ├── kinematics/  (Step 5)
│       └── export/      (Step 6)
├── pyproject.toml
├── install.bat          ← Run this to install
├── INSTALL.md           ← You're reading this
└── USER_GUIDE.md
```

### How to Copy

**Option A: USB Drive (Default)**
1. Copy `<shared drive>\MouseReach\` to USB
2. Plug into new machine
3. Copy to `<shared drive>\MouseReach\`

**Option B: Network Share**
1. Map the shared network drive on new machine
2. Copy folder directly

**Option C: Zip and Transfer**
1. Right-click MouseReach folder → Send to → Compressed folder
2. Transfer zip file
3. Extract to `<shared drive>\MouseReach\`

### Alternative: Install on a Local Drive

If you need to install on a local drive:

```
To:   C:\MouseReach\  (or any local path)
```

This works fine for testing, but remember:
- Update the configuration after install (Part 6)
- GPU machine must reach the SAME shared pipeline folder
- NAS/archive paths can be different

---

## Multi-Machine Considerations

MouseReach runs on one machine or several. Each machine has a role (`watcher.mode`):
**GPU PCs** (dlc_pc) cut collages and pose videos with DeepLabCut; one **processing
machine** (processing_server) analyzes the posed videos and files the results. All of
them share one pipeline folder (`nas_root`).

**A lab with ONE PC** uses the single-machine role (`standalone`): that PC does
everything -- cuts, poses (it needs an NVIDIA graphics card), analyses, takes reviewed
videos back and files. `mousereach-setup` asks "Is this the only machine that will run
MouseReach?" first; answer yes and it writes the role, names the watcher database and
builds the pipeline folder (with `pipeline_versions.json`). The pipeline folder and the
processing root must be two different folders. The step-by-step walkthrough for a
one-PC lab is `docs/STANDALONE_LAB.md`.

The shared location you choose here affects the GPU machine:

| Component | Machine | Location |
|-----------|---------|----------|
| MouseReach Code | Each machine | wherever you cloned it (often beside `<processing_root>`) |
| Conda Environment | Each machine | that machine's conda environment folder |
| Shared pipeline folders (Unanalyzed, Processing\Posed, Processing\Review, Processing\Failed, Analyzed) | **All** (shared) | `<nas_root>` |
| Local working folders (DLC_Queue, Processing) | Each machine | `<processing_root>` |
| NAS Archive (raw videos) | All (shared) | configurable |

**Key Point:** The GPU machine must be able to reach the SAME `<nas_root>` folder. This means:
- Every machine needs network access to the shared drive
- Or the shared drive is a mapped network location (UNC path)
- Configure the paths identically on both machines (Part 6)

If you're setting this up for a single machine only, you can use any drive. But if you plan to use a GPU machine later, put the pipeline folder on shared storage to keep things consistent.

---

## Prerequisites

Before installing, the new machine needs:

1. **Anaconda or Miniconda** - [Download Miniconda](https://docs.conda.io/en/latest/miniconda.html)
   - Download the Windows 64-bit installer
   - Run installer, accept defaults
   - Check "Add to PATH" if asked

2. **NVIDIA GPU + Drivers** (for fast DLC processing)
   - Update drivers: [nvidia.com/drivers](https://www.nvidia.com/drivers)
   - Not required but strongly recommended

3. **FFmpeg** (for video cropping in Step 0)
   - Download from [ffmpeg.org](https://ffmpeg.org/download.html)
   - Or install via conda: `conda install -c conda-forge ffmpeg`

---

## Part 1: Create Conda Environment (on the Shared Drive)

**Important:** In a shared-drive setup, create the conda environment ON the same drive where MouseReach code lives. This keeps everything together. (If napari starts slowly from a network drive, see "Slow Startup on Network Drives" under Troubleshooting.)

### Step 1a: Choose Your Environment Location

For example:
```
<shared drive>\conda_envs\mousereach\
```

Or if you prefer a different structure:
```
<shared drive>\<any folder>\conda_envs\mousereach\
```

### Step 1b: Open a Terminal and Set Environment Path

Open a terminal with conda access:
- **VS Code:** Open `<shared drive>\MouseReach\` → Terminal → New Terminal
- **Or:** Open Anaconda Prompt from Start Menu

If using VS Code and conda isn't recognized, run this once in Anaconda Prompt first:
```bash
conda init powershell
```
Then restart VS Code.

### Step 1c: Create Environment on the Shared Drive

Create the environment on the shared drive with an explicit prefix:

```bash
# Use -p (prefix) to specify the exact location on the shared drive
conda create -p <shared drive>\conda_envs\mousereach python=3.10 -y

# Activate the environment
conda activate <shared drive>\conda_envs\mousereach
```

> ⚠️ **Important:**
> - You must run `conda activate <shared drive>\conda_envs\mousereach` (or your chosen path) every time you open a new terminal
> - Using `-p` (prefix) instead of `-n` (named environment) lets you control the exact location
> - This keeps the environment on the same drive as your code

---

## Part 2: Install DeepLabCut

DeepLabCut requires conda for proper installation (especially GPU support):

```bash
# Install DeepLabCut with GPU support via conda-forge
conda install -c conda-forge deeplabcut -y

# Pin numpy to compatible version (DLC install may upgrade it)
pip install numpy==1.26.4
```

### Verify DLC Installation

```bash
python -c "import deeplabcut; print(f'DLC version: {deeplabcut.__version__}')"
```

### Verify GPU Detection (Optional but Recommended)

```bash
python -c "import tensorflow as tf; print('GPUs available:', len(tf.config.list_physical_devices('GPU')))"
```

If GPU is not detected, try:
```bash
conda install -c conda-forge cudatoolkit=11.8 cudnn=8.6 -y
```

---

## Part 3: Install Additional Dependencies

```bash
# Napari for review tools (with all extras)
pip install "napari[all]"

# OpenCV for video processing (may already be installed)
pip install opencv-python

# Excel export support
pip install openpyxl

# Additional utilities
pip install tqdm
```

### Fix NumPy/TensorFlow Compatibility

The above may upgrade NumPy to a version incompatible with TensorFlow. Fix this:

```bash
# Downgrade numpy to compatible version
pip install numpy==1.26.4

# Install missing TensorFlow dependencies
pip install keras-preprocessing libclang tensorflow-io-gcs-filesystem
pip install "protobuf>=3.9.2,<3.20"
```

### Verify DLC Still Works

```bash
python -c "import deeplabcut; print('DLC OK')"
```

If this prints "DLC OK", continue. If you get errors, reinstall DeepLabCut:
```bash
conda install -c conda-forge deeplabcut -y --force-reinstall
```

---

## Part 4: Install MouseReach Pipeline

Navigate to the MouseReach folder:

```bash
cd <shared drive>\MouseReach
```

### Install MouseReach (Single Unified Package)

```bash
# Install MouseReach (includes all steps in one package)
pip install -e .
```

This gives you:
- The `mousereach` command which launches all tools in a single napari window with tabs
- All individual CLI commands (mousereach-crop, mousereach-segment, etc.)
- Napari plugins for all review tools

### Fix NumPy (Important!)

The install may upgrade NumPy. Pin it back:

```bash
pip install numpy==1.26.4
```

---

## Part 5: Verify Installation

```bash
# Check Python and key packages
python --version                    # Should be 3.10.x
python -c "import deeplabcut; print('DeepLabCut: OK')"
python -c "import napari; print('Napari: OK')"
python -c "import cv2; print('OpenCV: OK')"

# Check MouseReach CLI commands
mousereach-crop --help              # Step 0: Video cropping
mousereach-dlc-quality --help       # Step 1: DLC quality check
mousereach-segment --help           # Step 2: Segmentation
mousereach-detect-reaches --help    # Step 3: Reach detection
mousereach-detect-outcomes --help   # Step 4: Pellet outcomes
mousereach-grasp-analyze --help     # Step 5: Kinematic features
mousereach-export --help            # Step 6: Export to Excel

# Check Napari plugin
napari  # Once Napari loads, click on plugins in toolbar. Should see: Plugins -> MouseReach - Mouse Reaching Behavior Analysis -> Step 2b - Review Boundaries
```

---

## Part 6: Configure Pipeline Paths

### Step 1: Set Your Machine Role

Each PC in the lab plays a specific role. Setting the role tells the setup
wizard what defaults to use. The roles are the profile names in your lab
profiles file (see Step 6 of the appendix); the names below are the
template's:

```bash
# See available roles
mousereach-setup --list-roles

# Set this PC's role (pick one)
mousereach-setup --set-role "Recording + GPU PC"  # Records videos, cuts + poses on its GPU
mousereach-setup --set-role "GPU PC"              # Cuts + poses on its GPU
mousereach-setup --set-role "Processing Server"   # Reach detection + kinematics
```

This saves a small file (`~/.mousereach/machine_role.json`) that the wizard
reads on this machine. If you skip this step, the wizard looks in the lab profiles
file for a profile that matches this PC (by hostname, or the drive rules a profile
gives), or asks you for every path.

### Step 2: Run the Setup Wizard

```bash
mousereach-setup
```

The wizard prompts for:
1. **Data Repository** - Root of your long-term storage (NAS mount)
2. **Shared Pipeline Folder** (`nas_root`) - The folder on that storage holding
   `Unanalyzed`, `Processing`, `Analyzed` and `pipeline_versions.json`. Every
   machine in the lab points at the same one. Without it, nothing that works on
   shared folders (watcher, intake, review queues) will run: each says
   "nas_root is not configured" and names this command.
3. **Processing Root** (REQUIRED) - Parent folder for this machine's DLC_Queue and Processing folders, on a fast local disk (Failed is in the shared pipeline folder)
4. **Watcher** (optional) - Automated pipeline for a pipeline PC
5. **Pipeline Directories** - if any of this machine's working folders or the shared
   pipeline folders do not exist yet, it lists them and asks "Create them now? [Y/n]".

If you set a machine role, defaults are pre-filled — just hit Enter through.

Configuration is saved to `~/.mousereach/config.json`. Saving changes only the
settings the wizard asks about; everything else in that file (backup folders,
watcher settings it does not ask about) is kept.

### Step 3: Build Pipeline Index (Important for Fast Startup!)

```bash
mousereach-index-rebuild
```

This creates `pipeline_index.json` in your PROCESSING_ROOT folder. Without this
index, the dashboard and batch widgets will scan folders on every startup (slow
on network drives).

### Verify Configuration

```bash
mousereach-setup --show
```

### Step 4 (once per lab, not per PC): The Lab Settings File

Some settings are the same for everyone in the lab -- for example where the
lab's hand-scores file is. Instead of typing them into every person's
`config.json` on every PC, the lab writes them ONCE into a file on the shared
storage drive. Every PC and every person then reads that same file.

**Where it goes:** in the shared pipeline folder -- the folder your
`nas_root` setting names (the one holding `Unanalyzed`, `Processing` and
`Analyzed`) -- with exactly this name:

```
<storage root>\mousereach_lab_config.json
```

MouseReach finds it from `nas_root` alone. There is nothing to set on each PC
and no environment variable.

**What it holds** (today: the `hand_scores` and `filing` sections; replace
everything in `<angle brackets>`, use `\\` between folder names in a path):

```json
{
    "hand_scores": {
        "path": "<path to hand_pellet_scores.csv>",
        "required_projects": ["PROJECT_A"]
    },
    "filing": {
        "PROJECT_A": {"folder": "<Grant>/PROJECT_A", "cohort_folder": "{CODE}_{NN}"},
        "PROJECT_B": {"folder": "<Grant>/PROJECT_B", "cohort_folder": "{CODE}_{NN}"}
    }
}
```

**`filing` -- where each project's finished videos are filed.** One line per
project code (the capital letters an animal id starts with). `folder` is the
folder under `Analyzed` the project's videos go in -- one or more names with
`/` between them, so projects of one grant can sit together in the grant's
folder. `cohort_folder` names the folder inside it for each cohort: `{CODE}` is
replaced by the project code and `{NN}` by the two-digit cohort number, so
`"{CODE}_{NN}"` gives `PROJECT_A_03` for cohort 3; `"{CODE}"` alone puts every
cohort in one folder. With the example above, video `20260101_PROJECT_A0304_P1`
would be filed in `Analyzed\<Grant>\PROJECT_A\PROJECT_A_03\`.

- A project with no line here is filed in `Analyzed\<CODE>\<CODE>\` (for
  example `Analyzed\PROJECT_C\PROJECT_C\`).
- A line that could file somewhere unexpected (a drive letter, `..`, an empty
  name, anything but `{CODE}`, `{NN}` and plain text in `cohort_folder`) is
  refused: the video is not filed, and the watcher log says which line is
  wrong. Nothing is filed in a guessed place.
- Changing a line does NOT move videos already filed. Until they are moved to
  the new folder, the reconcile report lists them as in the wrong place. Move
  them with the watcher stopped (see docs/PIPELINE_AS_BUILT.md, "Filing
  folders come from the lab settings").
- A changed line reaches every running watcher within a minute.

To make it: open Notepad, paste the text above, fill in your values, and save
it as `mousereach_lab_config.json` (choose "All files" as the type so Notepad
does not add `.txt`) in the storage root.

**Which value wins:**

1. A person's own `%USERPROFILE%\.mousereach\config.json`, if it has the
   setting (the whole `hand_scores` section, not single lines of it).
2. Otherwise the lab settings file.
3. Otherwise the setting is unset, exactly as before the file existed.

**If the file has a mistake in it** (a missing comma, say): it is NOT read as
empty. Videos waiting for the hand-score check are held and shown in red on the
Pipeline Dashboard, with a message naming the file and the line; filing keeps
the folders it last read (a watcher that has read none since it started does
not file until the file is fixed). Open the file in Notepad, fix the line the message
names, save -- the held videos then carry on by themselves.

So nothing that already works changes, and one person can still override a
setting for themselves by putting it in their own `config.json`.

**Except `filing`:** it is read from the lab settings file ONLY. A `filing`
section in a person's own `config.json` is ignored, because one machine filing
videos somewhere else would hide them from every other machine.

**If something is wrong:** if the file is missing, MouseReach says so once (a
warning naming the file) and carries on with the setting unset. If it exists but
cannot be read (not valid JSON, or empty), or the shared folder cannot be reached,
the hand-score check and filing stop and wait as described above; other settings
carry on unset. A running watcher and an open review window read the file
again each time they need it, so a fix takes effect without a restart.

---

## Daily Usage

Every time you start working:

```bash
# 1. Open Anaconda Prompt (or terminal)

# 2. Activate environment (using your chosen path from Part 1)
conda activate <shared drive>\conda_envs\mousereach

# 3. Navigate to MouseReach (optional but recommended)
cd <shared drive>\MouseReach

# 4. Launch MouseReach (unified interface with all tools)
mousereach

# Or launch with a video pre-loaded:
mousereach "path/to/video.mp4"

# Review: open the Review Queues tab, or
mousereach-review-tool

# Or open only the Run Pipeline tab:
mousereach --step 2
```

### Alternative: Individual CLI Commands

```bash
mousereach-segment --help      # Step 2 batch segmentation
mousereach-detect-reaches -i Processing/    # Step 3 batch reach detection
mousereach-detect-outcomes -i Processing/   # Step 4 batch outcome detection
```

---

## CLI Commands Reference

| Step | Module | Main Command | Review Command |
|------|--------|--------------|----------------|
| 0 | mousereach.video_prep | `mousereach-crop` | - |
| 1 | mousereach.dlc | `mousereach-dlc-batch` | `mousereach-dlc-quality` |
| 2 | mousereach.segmentation | `mousereach-segment` | `mousereach-segment-review` (Napari) |
| 3 | mousereach.reach | `mousereach-detect-reaches` | `mousereach-review-reaches` |
| 4 | mousereach.outcomes | `mousereach-detect-outcomes` | `mousereach-review-pellet-outcomes` |
| 5 | mousereach.kinematics | `mousereach-grasp-analyze` | `mousereach-grasp-review` |
| Sync | mousereach.sync | `mousereach-sync` | `mousereach-sync-status` |
| 6 | mousereach.export | `mousereach-export` | `mousereach-summary` |

---

## Troubleshooting

### The shared drive dropped

Do nothing: the watchers wait and resume on their own. While the shared pipeline
folder does not answer, each watcher logs "Shared drive unavailable since HH:MM --
waiting" (once, then hourly), does no shared-drive work and marks no video failed;
it logs "Shared drive back after N min ... resuming" when the drive answers. A
watcher started during the outage waits instead of exiting. If the drive letter's
mapping disappeared completely, the watcher maps it again to the share it had. To
stop a watcher during the outage, create `watcher_stop.flag` as usual; it is obeyed.
Only if the drive answers again and a watcher still says it is waiting, look at its
log.

### Slow Startup on Network Drives (napari takes 2-3 minutes)

If your conda environment is on a network drive (mapped drive, UNC path), **napari will be extremely slow** (2-3 minutes) because it scans all installed packages over the network during plugin discovery.

**THE FIX: Move conda environment to local C: drive:**
```bash
# Create NEW environment on local C: drive
conda create -p C:\conda_envs\mousereach python=3.10 -y
conda activate C:\conda_envs\mousereach

# Install MouseReach (code stays on the shared drive, packages on C:)
cd <shared drive>\MouseReach
pip install -e .
```

This keeps:
- **Code on the shared drive** (for multi-machine access, version control)
- **Packages on C:** (fast local storage for napari startup)

After this change, `mousereach` should start in 30-60 seconds instead of 3 minutes.

**Why this works:** Napari scans all installed packages at startup to discover plugins. On a network drive, each package check is a network round-trip. With 200+ packages, this takes minutes. On a local drive, it takes seconds.

**PowerShell execution policy issues:**
```powershell
mousereach-fix-powershell  # Run once to fix script execution on network drives
```

### "conda: command not found"
- Use **Anaconda Prompt**, not regular Command Prompt or PowerShell

### "No module named 'deeplabcut'"
- Make sure environment is activated: `conda activate mousereach`
- Reinstall: `conda install -c conda-forge deeplabcut -y`

### DLC is slow (using CPU instead of GPU)
- Check GPU: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`
- Update NVIDIA drivers
- Install CUDA toolkit: `conda install -c conda-forge cudatoolkit=11.8 -y`

### "No module named 'napari'"
```bash
pip install "napari[all]"
```

### Napari plugin not showing
```bash
# First activate your conda environment
conda activate <shared drive>\conda_envs\mousereach

# Navigate to MouseReach
cd <shared drive>\MouseReach

# Reinstall with force
pip install -e . --force-reinstall

# Restart napari
```

### PyQt5 / Qt errors
```bash
pip uninstall PyQt5 PyQt5-sip PyQt5-Qt5 -y
pip install PyQt5
```

### Permission denied errors
- Run Anaconda Prompt as Administrator, OR
- Use `pip install --user -e .`

---

## Environment Backup

Once everything works, save your environment:

```bash
conda env export > environment.yml
```

To recreate later:
```bash
conda env create -f environment.yml
```

---

## Starting Fresh

If you need to completely reinstall:

```bash
conda deactivate
conda env remove -n mousereach
# Then start over from Part 1
```

---

## Version Info

This guide was tested with:
- Python 3.10
- DeepLabCut 2.3.x
- TensorFlow 2.x
- CUDA 11.8
- Windows 10/11

---

## Appendix: Deploy the Watcher on the NAS PC (Step by Step)

**What this does:** Sets up a PC to process new reaching videos automatically.
What it does depends on its role (`watcher.mode`): a GPU PC (dlc_pc) cuts
collages and poses the videos with DLC, then puts them in Processing\Posed; the
processing machine (processing_server) takes them from there, runs segmentation,
reach detection, outcomes and kinematics, and files the results in Analyzed. (A
GPU PC with `watcher.also_process` true does both itself.)

Only one machine of a lab runs the version scan and asks for new poses. The
processing server does. A single machine (`standalone`, or a GPU PC with
`also_process`) does it only when the lab profiles file (`lab_profiles.json`,
where setup looks for it or in the storage root) names no other machine as
`processing_server`. `watcher.handles_reprocessing` (true or false) in a
machine's settings overrides this; set it false on a second processing machine
that no profile lists.

**You can drop new videos at any time**, even while the watchers are running
on several machines: collages into `Unanalyzed\Multi-Animal`, already-cut
single-animal videos into `Unanalyzed\Single_Animal`. Copy them straight off
the recording PC. A video is only taken once it has stopped changing (so a
copy still in progress is never picked up half-finished), and only one machine
takes each video. A single a machine has taken moves into a hidden
`Single_Animal\.inflight\<machine>\` folder while that machine works on it --
leave that folder alone; see USER_GUIDE.md, "File Organization".

**Before you start, make sure:**
- The PC can see the NAS (its drive letter shows up in File Explorer)
- You know where your DLC model lives (a file called `config.yaml` — ask if unsure). MouseReach
  ships no model: it needs a trained DeepLabCut project with MouseReach's body parts (listed in
  docs/STANDALONE_LAB.md, "What the computer needs"), and an NVIDIA graphics card to pose with it.

---

### Step 1: Open a Terminal

1. Click the **Start** button (bottom-left corner of the screen)
2. Type **Anaconda Prompt**
3. Click on **Anaconda Prompt** when it appears in the search results
4. A black window with white text will open — this is your terminal

---

### Step 2: Install Git (if you don't already have it)

Type this and press **Enter**:

```
git --version
```

**If you see a version number** (like `git version 2.43.0`), Git is already
installed. Skip to Step 3.

**If you see an error** like `'git' is not recognized`, you need to install Git:

1. Open a web browser
2. Go to: **https://git-scm.com/download/win**
3. The download should start automatically — if not, click the download link
4. Run the installer that downloads
5. Click **Next** on every screen — accept all the defaults
6. When it finishes, **close your Anaconda Prompt and open a new one**
   (Git won't work in the old window)

Now try `git --version` again. You should see a version number.

---

### Step 3: Download MouseReach from GitHub (First Time Only)

**If MouseReach is already on this PC**, skip to Step 4.

**If this is a brand new PC** and MouseReach has never been downloaded here:

**3a.** First, go to the drive where you want to put MouseReach.

> **Which drive?** Pick any drive with enough space. Each lab is different:
> use whatever drive makes sense for your setup.
> Ask your lab manager if you're not sure.

Type your drive letter and press **Enter**. For example:

```
D:
```

Then go to the root of that drive:

```
cd \
```

**3b.** Now download MouseReach from GitHub. Type this exactly and press **Enter**:

```
git clone <repository URL>
```

You'll see progress messages as it downloads. When it's done, you'll have a
new folder called `MouseReach` on your drive.

**3c.** Go into that folder:

```
cd MouseReach
```

You can verify where you are by typing `cd` by itself — it will print the
full path (e.g. `D:\MouseReach`).

Now skip to Step 5 (you already have the latest code since you just downloaded it).

---

### Step 4: Update MouseReach (If Already Downloaded)

If MouseReach was already on this PC from a previous install, update it:

**4a.** Go to the MouseReach folder (use your PC's drive letter — see
Step 3):

```
cd D:\MouseReach
```

**4b.** Download the latest changes:

```
git pull
```

You should see a list of files being updated. If you see "Already up to date",
that's fine — it means you already have the latest version.

---

### Step 5: Install MouseReach into Python

**5a.** First, create the MouseReach environment (skip this if you already did
it before — it won't hurt to try, it will just say it already exists):

```
conda create -n mousereach python=3.10 -y
```

**5b.** Activate the environment:

```
conda activate mousereach
```

You should see `(mousereach)` appear at the beginning of the line.

**5c.** Install MouseReach:

```
pip install -e .
```

(That's `pip install -e` followed by a space and a period/dot.)

Wait for it to finish. You'll see several lines scroll by.
When you see your cursor back with `(mousereach)` at the start, it's done.

> **Note:** If this PC needs DeepLabCut for the watcher, also do Parts 2–3
> from the main install guide above (install DLC, napari, opencv, etc.)
> before continuing.

---

### Step 6: Set Up the Lab Profiles File

This file describes the PCs in your lab -- what each one does and its
folders -- so that setup can fill in a PC's settings for you. Your lab
writes it once; every PC then reads the same copy.

**6a.** If your lab already has this file (ask whoever set up the last PC),
skip to 6d.

**6b.** Otherwise copy the template, from the MouseReach folder:

```
copy src\mousereach\setup\lab_profiles.json.example "%USERPROFILE%\.mousereach\lab_profiles.json"
notepad "%USERPROFILE%\.mousereach\lab_profiles.json"
```

**6c.** In Notepad, for each kind of PC in your lab, replace every value in
`<angle brackets>`: the PC's hostname (type `hostname` in a terminal to see
it), the shared and local folders, the DLC model's `config.yaml`, and -- on a
PC that also records videos -- the recording program's name as Task Manager
shows it (for example `obs64.exe`) and the days and hours recording can
happen. Delete any profile your lab does not use. Use double backslashes
`\\` between folder names. Save with **Ctrl+S** and close Notepad.

**6d.** Make the file reachable from every PC. Either copy it to
`%USERPROFILE%\.mousereach\lab_profiles.json` on each PC, or keep ONE copy on
the shared drive and point each PC at it once:

```
setx MOUSEREACH_LAB_PROFILES "<shared drive>:\<path>\lab_profiles.json"
```

(Open a new terminal afterwards; `setx` does not change the one you typed it in.)

Setup looks in that order: the `MOUSEREACH_LAB_PROFILES` file, then
`%USERPROFILE%\.mousereach\lab_profiles.json`, then
`src\mousereach\setup\lab_profiles.json`. The `.example` template itself is
never used to set up a PC. `mousereach-setup --list-roles` shows which file
it found.

---

### Step 7: Tell This PC Its Role

Type this, using the profile's `"name"` from the file (the template's are
"Recording + GPU PC", "GPU PC" and "Processing Server"), then press **Enter**:

```
mousereach-setup --set-role "GPU PC"
```

You should see:

```
Machine role set to: GPU PC
  Saved to: C:\Users\YourName\.mousereach\machine_role.json
  Description: Cuts and poses videos on its GPU; no recording here, so no pause settings.

Run 'mousereach-setup' to configure paths for this role.
```

A PC whose hostname is in the file is also found without this step; setting
the role makes it certain.

---

### Step 8: Run the Setup Wizard

Type this exactly, then press **Enter**:

```
mousereach-setup
```

The wizard will ask you a series of questions. Because you set the role in
Step 7, it already knows the answers — **just press Enter for each question**
to accept the defaults.

It will ask about:
1. **Data Repository** (where your NAS is) — press **Enter**
2. **Shared Pipeline Folder** (the pipeline folder on the NAS) — press **Enter**
3. **Processing Root** (where this PC's working folders are) — press **Enter**
4. **Watcher settings** (DLC path, GPU, polling) — press **Enter** for each

The profile's other settings are saved too, without questions: the PC's role
(`mode`, `also_process`) and, on a recording PC, the recording program to
pause for and the days and hours recording can happen. A setting this PC
already has is never replaced by the profile's.

When it says "Configuration saved!", you're done with setup.

**On the processing server only:** the settings must say
`"mode": "processing_server"` in the `watcher` section AND name the watcher
database, `watcher.db_path` (the lab profile's server entry carries both). The
watcher refuses to start without `db_path`, and so does every tool run from a
login whose settings say `processing_server` but lack it -- they print "...
name no watcher database (watcher.db_path) ..." and change nothing. The
refusal keys on the mode: a login whose settings carry NO `watcher.mode` is
taken for a GPU PC and, without any message, uses `watcher.db` in its
processing folder -- on the processing server an old file the watcher may not
use. So in EVERY login on the processing server (reviewers' logins included),
check that the `watcher` section has both `mode` and `db_path`. On a new server where no watcher
has run yet, choose the file the watcher should create (for example
`<processing root>\watcher.db`), put it in the `watcher` section of
`~/.mousereach/config.json` (or the Watcher Control panel's settings), and put
the SAME value, with `"mode": "processing_server"`, in the settings of every
other login on that machine that uses MouseReach (reviewers' logins included). `mousereach-watch-status` prints the
file in use on its first line, `[watcher db] <path>`.

---

### Step 9: Test the Watcher (Dry Run)

Before starting for real, do a test run that doesn't actually process anything:

```
mousereach-watch --dry-run
```

This shows what the watcher *would* do without doing any of it: the paths it
uses, how many videos its database holds in each state, what is waiting in the
folders it serves, the lab's work order, and the one piece of work it would take
next. It only reads -- nothing is created, moved or written -- so it is safe to
run at any time, even while the watcher is running. Check that the paths look
right and there are no errors.

---

### Step 10: Start the Watcher

When you're ready to process videos for real:

```
mousereach-watch
```

The watcher is now running. Every `poll_interval_seconds` (30 by default) it looks
for work. On a GPU PC (mode dlc_pc, the default) it cuts new collages into
single-animal videos, poses them with DLC on the GPU and puts each posed video in
Processing\Posed. On the processing machine (mode processing_server) it takes posed
videos from there, runs segmentation, reach detection, outcome detection and
kinematics, holds a video for review when a check needs a person, and files
finished videos in Analyzed. After each look for new work the processing machine
goes on with the videos that are ready for up to `drain_seconds` (300 by default;
0 = one video per look), so a backlog is worked through instead of looked at.
`pipeline_lanes` (1 by default) runs that many videos at once through the
pipeline steps and filing, each in its own worker process. It is also the number
**Run chosen videos...** and `mousereach-run-videos` start at (changeable there).
Each look takes back finished reviews from the review queues: it looks at the
bundles that changed and at a share of the rest, so that every bundle is looked
at in full at least every `review_return_sweep_seconds` (3600 by default; 0 =
every bundle on every look).

**To stop the watcher:** Press **Ctrl+C** in the terminal window.

**To check status without stopping:** Open any terminal and run:

```
<env folder>\Scripts\mousereach-watch-status.exe
```

Or activate the environment first:

```
conda activate mousereach
mousereach-watch-status
```

Additional status options:
- `mousereach-watch-status --by-animal` — per-animal breakdown with QC
- `mousereach-watch-status --log 20` — show last 20 processing log entries
- `mousereach-watch-status --json` — machine-readable JSON output

#### Pausing while you film

Recording always comes first: a video that drops frames can never be filmed
again, while any pipeline work can be done later. There are two ways to keep
this PC from working while you film. On a PC that records, set up the first
one.

**The size the recording program records at.** A recording of several cameras
must be **1920 x 1080**: set both the base (canvas) size and the output size of
your recording program to that (in OBS: **Settings > Video**). A recording of any
other size is not cut; see [docs/RECORDING_ISSUES.md](docs/RECORDING_ISSUES.md),
"The frame size of a recording".

**A. Let the PC pause itself whenever the recording program is open (set up once)**

1. Open your recording program. Then open Task Manager (press
   **Ctrl+Shift+Esc**), click the **Details** tab, and find the recording
   program in the list. Its name is in the **Name** column, for example
   `recorder.exe`.
2. Tell MouseReach that name. Either:
   - in MouseReach, open **Watcher Control**, type the name into
     **Pause while these programs are running**, and press **Save config**, or
   - in a terminal, run `mousereach-watch-recorders --add recorder.exe`
     (with your program's name).
3. Check the answer. With the recording program still open, the message after
   **Save config** (or the output of `mousereach-watch-recorders`) must say the
   program is **running**. If it says none of the programs is running while
   yours IS open, the name does not match: copy it again from the Details tab.

You do not need to restart the watcher. A running watcher picks up the change
by itself within about a minute.

From then on:

- **Close the recording program whenever you are not recording.** While it is
  open, this PC does no new pipeline work, all day if it is left open -- unless
  you set the recording time (A2 below), outside which an open program is ignored.
- While it is open, nothing new starts. A pose (DeepLabCut) that was part-way
  is stopped and put back in the queue; it runs again later, nothing is lost,
  and the video is not marked failed. A collage crop that had started is stopped
  too: its half-made videos are deleted and the collage waits to be cut again (not
  marked failed).
- After you close it, the PC waits 2 minutes and then starts working again by
  itself (in case you open the program again straight away). To change the
  wait, set **Resume after (seconds)** in Watcher Control, or run
  `mousereach-watch-recorders --grace 300`.
- While it holds the PC, Watcher Control shows **Paused: recorder.exe is
  running** next to the Pause button (and **Watching for: ...** when nothing
  holds it). The Dashboard's health line says PAUSED and why. In a terminal,
  `mousereach-watch-toggle --status` or `mousereach-watch-status` say the same.
- The **Resume** button cannot override an open recording program. Close the
  program instead.
- If it says **cannot check for recording programs**, the PC stays paused on
  purpose, because it cannot tell whether you are recording. The message names
  what is missing; ask for help if you cannot fix it.

To stop pausing for a program: remove the name in Watcher Control and press
**Save config**, or run `mousereach-watch-recorders --remove recorder.exe`.

**A2. Tell the PC when recording can happen at all (recommended)**

If the recording program is sometimes left open after the day's recording, the
PC would sit idle until someone closes it. If your lab only records on certain
days and between certain hours, say so, and outside that time an open recording
program no longer pauses the PC. Inside that time nothing changes: an open
program pauses it as before.

- In Watcher Control, fill in **Recording happens only on (days)** (for example
  `Mon-Fri`) and **...between (hours)** (for example `08:00-18:00`, on this PC's
  clock), then press **Save config**. Or run
  `mousereach-watch-recorders --days Mon-Fri --hours 08:00-18:00`.
- Leave a box empty for "any day" or "any hour" (`--days any`, `--hours any`).
- `mousereach-watch-recorders` shows the recording time and whether it is
  inside it right now.
- Set it to cover every time anyone might record. Outside it, a recording made
  with a pose running could drop frames.
- To pause for the whole recording time whether or not the program is open, put
  `"pause_during_recording_hours": true` in the `watcher` section of
  `~/.mousereach/config.json` (default false; needs the days and/or hours above).

**B. Pause by hand**

Press **Pause** in Watcher Control, double-click the **MouseReach Toggle**
shortcut on the Desktop, or run `mousereach-watch-toggle --pause`. It stays
paused until you press **Resume** or run `mousereach-watch-toggle --resume`.
A pause by hand does not stop a pose that is already running; that pose
finishes first. **Run Once** does not start while the watcher is paused.

**Pausing is not stopping.** A paused watcher is still running and starts work
again by itself. To stop the watcher completely, press **Ctrl+C** in its
terminal window (it finishes the video it is on, then exits), or press **Stop**
in Watcher Control if you started it there.

---

### Step 11: Auto-Launch on Login (Optional)

The `deploy/` folder in the MouseReach repo contains portable batch scripts.
To install:

1. **Startup script:** Copy `deploy/MouseReach-Watcher-Startup.bat` to your
   Startup folder (`Win+R` → `shell:startup`)
2. **Toggle shortcut:** Copy `deploy/MouseReach-Toggle.bat` to your Desktop

`deploy\install.bat` makes both copies for you once your PCs' hostnames are written
into it (it ships with EXAMPLE-HOST placeholders).

Set `MOUSEREACH_ENV` (the environment folder), `MOUSEREACH_NAS_ROOT` (the shared
pipeline folder) and `MOUSEREACH_PROCESSING_ROOT` (this PC's processing root) as user
environment variables. MouseReach itself also reads `MOUSEREACH_PROCESSING_ROOT` and
`MOUSEREACH_NAS_DRIVE` as `processing_root` / `nas_drive` when config.json has none,
so keep them equal to config.json.

The startup script finds the MouseReach environment from the
`MOUSEREACH_ENV` user environment variable, or in the default conda
environment locations; the toggle script searches a fixed list of
environment folders (see the script).

On login, the startup script automatically:
1. Waits for the shared pipeline folder (`MOUSEREACH_NAS_ROOT`, if set) to be available
2. Launches the watcher daemon in its own terminal window
3. Opens a window that shows the watcher log live (`<processing root>\watcher_logs\watcher.log`,
   found through `MOUSEREACH_PROCESSING_ROOT` or `MOUSEREACH_NAS_ROOT`); it closes when
   the watcher stops

The **MouseReach Toggle** shortcut lets you quickly pause/resume processing
without opening a terminal. On a PC that records, also list the recording
program so the PC pauses itself (see "Pausing while you film" in Step 10).

To disable auto-launch, delete the batch file from the Startup folder
(`Win+R` → `shell:startup`).

---

### Quick Reference Card

Once setup is done, daily usage is just:

```
conda activate mousereach
mousereach-watch
```

Or just log in — the watcher starts automatically if the startup script is installed.

Useful commands (no environment activation needed):
- `<env folder>\Scripts\mousereach-watch-status.exe` — check progress
- `<env folder>\Scripts\mousereach-watch-toggle.exe` — pause/resume

(`<env folder>` is the folder of the mousereach conda environment.)


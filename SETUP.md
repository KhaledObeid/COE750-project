# Setting up the project on another computer

This guide takes a fresh computer to a working copy of the project. There are three levels, and each one is independent of the next:

1. **Core** (Linux or Windows, CPU only): the 2D simulator, training, evaluation, all experiments and the tests. This is all you need to check or reproduce the reported 2D results.
2. **Gazebo** (optional, Ubuntu 22.04 only): the same decisions executed by a simulated robot with ROS 2 and Nav2.
3. **Report** (optional): rebuild the IEEE PDF from its LaTeX source.

The repository already contains the trained policies (`runs/*/best_model.zip`), the house pools (`data/houses/`), every results file and every figure. Nothing has to be retrained to inspect or rerun the evaluation.

## Requirements and versions

### Hardware

- Any 64-bit x86 computer. No GPU is needed: everything runs on the CPU.
- About 1.5 GB of free disk for the Python environment (most of it is PyTorch).
- The reported results were produced on an Intel Core i5-1035G1 (4 cores, 8 threads) running Ubuntu 22.04.5 LTS.

### Python packages (core)

These are pinned in `requirements.txt` and are the exact versions used for the reported results.

| Package | Version | Used for |
|---|---|---|
| Python | 3.12 or newer (3.14.6 used) | everything; numpy 2.5.5 does not install on older Python |
| numpy | 2.5.5 | all numerical code |
| torch (CPU build) | 2.15.0 | the PPO networks |
| gymnasium | 1.4.0 | the environment interface |
| stable-baselines3 | 2.9.2 | PPO |
| sb3-contrib | 2.9.2 | MaskablePPO (PPO with action masking) |
| matplotlib | 3.11.2 | figures |
| Pillow | 13.0.0 | demo video side panels |
| pytest | 9.2.0 | tests |
| prior | 1.0.3 | optional: only to download ProcTHOR-10K for the ProcTHOR conversion |

### System software (only for the optional parts)

| Software | Version used | Needed for |
|---|---|---|
| Ubuntu | 22.04.5 LTS | Gazebo part (ROS 2 Humble supports only 22.04) |
| ROS 2 Humble (`ros-humble-desktop`) | 0.10.0 | Gazebo part |
| Gazebo Fortress (`ignition-fortress`) | 6.18.0 | Gazebo part |
| ROS–Gazebo bridge (`ros-humble-ros-gz`) | 0.244.26 | Gazebo part |
| Nav2 (`ros-humble-navigation2`, `ros-humble-nav2-bringup`) | 1.1.20 | Gazebo part |
| ROS's system Python (`/usr/bin/python3`) | 3.10.12 | Gazebo runner |
| numpy for ROS's Python (`python3-numpy`) | 1.21.5 | Gazebo runner |
| OpenCV for ROS's Python (`python3-opencv`) | 4.5.4 | Gazebo demo recording |
| ffmpeg | 4.4.2 | demo videos and the report's demo figure |
| TeX Live with latexmk | TeX Live 2022, latexmk 4.76 | report build |
| `texlive-latex-extra`, `texlive-publishers`, `texlive-fonts-recommended` | from Ubuntu 22.04 | report build (`texlive-publishers` provides the IEEEtran class) |

## Step 1: Get the code

```bash
git clone https://github.com/KhaledObeid/COE750-project.git
cd COE750-project
```

If you copy the folder from another computer instead, do not copy the `.venv` folder: a virtual environment only works on the machine where it was made. Delete it and create a new one in Step 3.

## Step 2: Install Python 3.12 or newer

**Ubuntu 22.04** ships Python 3.10, which is too old. Install a newer one next to it (the system Python stays untouched, which ROS needs):

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.12 python3.12-venv
```

**Windows:** install Python 3.12 or newer from python.org and tick "Add python.exe to PATH" in the installer. Check it with `py -3.12 --version`.

## Step 3: Create the environment and install the packages

**Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build; the default Linux build is several GB larger
pip install -r requirements.txt
pip install -e .
```

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt      # on Windows the standard torch package is already the CPU build
pip install -e .
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and try again.

`pip install -e .` installs the project's own `trustmap` package in editable mode, so `python -m trustmap.<module>` works from the repository folder.

## Step 4: Check that it works

Run the tests (about 2 minutes; expect `90 passed`):

```bash
python -m pytest
```

This also works when ROS 2 is sourced in your shell: ROS adds seven pytest plugins that fail under the project's Python, and `pyproject.toml` switches them off by name.

Then run one trained policy against the baselines on 200 episodes per corruption level (about 15 seconds):

```bash
python -m trustmap.evaluate --model runs/conf_kappa1_lam0.5_table_seed0/best_model.zip --variant conf
```

It prints one table per corruption level ρ. At ρ = 0.8 the PPO-Conf row should show a regret of about 0.6 m, against about 6.8 m for the greedy map follower. If you see that, the core setup is complete.

## Step 5: Reproduce the results

The commands for every experiment, in order, are in the README section "Reproduce the results". Each one writes its results under `results/` and redraws its figures in `results/figures/`.

Approximate times on the 8-thread laptop above:

- House pools (`python -m trustmap.pool`): about 10 minutes. They are already in `data/houses/`, so this is only needed to check that they rebuild identically.
- Training all 28 reported policies (`python -m trustmap.train_all --workers 7`): about 6 hours (each run took 82–93 minutes, median 87, with 7 running at once). The trained policies are already in `runs/`, so the experiments below can be run without retraining.
- Each experiment (`trustmap.e0` to `trustmap.e3`, `trustmap.h4_check`): minutes, not hours.
- ProcTHOR-10K row: run `pip install prior==1.0.3` first. The conversion needs an internet connection once, to download the dataset.

## Step 6 (optional): Gazebo, Ubuntu 22.04 only

1. Install ROS 2 Humble with the official guide (Ubuntu, deb packages, the `ros-humble-desktop` variant): https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html
2. Install Gazebo Fortress with the official guide (it adds the OSRF package source, then `sudo apt install ignition-fortress`): https://gazebosim.org/docs/fortress/install_ubuntu
3. Install the bridge, Nav2 and the tools the runner uses:

   ```bash
   sudo apt install ros-humble-ros-gz ros-humble-navigation2 ros-humble-nav2-bringup \
                    python3-numpy python3-opencv ffmpeg
   ```

4. Check the installation:

   ```bash
   source /opt/ros/humble/setup.bash
   ign gazebo --versions        # should print 6.x
   ```

5. Build the Gazebo worlds, which are not stored in git, from the project's virtual environment:

   ```bash
   source .venv/bin/activate
   python -m trustmap.gazebo_export 200000 200001 200002 200003
   ```

   The exported policy `gazebo/policies/ppo_conf.npz` is already in the repository.

6. Run one house unattended (Gazebo, the bridge and Nav2 start headless and shut down at the end):

   ```bash
   gazebo/run_house.sh 200000 results/gazebo -- --policy gazebo/policies/ppo_conf.npz --policy follower
   ```

   The script uses ROS's own Python (`/usr/bin/python3`, 3.10), not the project's virtual environment. That Python needs only numpy, which is why the policy is exported as plain numpy weights. The complete 200-episode evaluation is `gazebo/run_evaluation.sh` (about 4–5 hours); the README section "Gazebo test" explains every option.

## Step 7 (optional): Build the report

**Ubuntu:**

```bash
sudo apt install latexmk texlive-latex-extra texlive-publishers texlive-fonts-recommended
cd report
latexmk -pdf main.tex
```

The report reads its figures from `../results/figures/` and `report/figures/`, and its tables from `report/tables/`. All of them are in the repository, so the build needs no Python step. On Windows, MiKTeX with latexmk works the same way. On Overleaf, upload the `report/` folder and the `results/figures/` folder in the same relative layout.

## Common problems

| Symptom | Cause and fix |
|---|---|
| `numpy==2.5.5` has no matching distribution | The virtual environment uses Python 3.11 or older. Delete `.venv` and create it with Python 3.12 or newer (Step 2). |
| pytest stops with `No module named 'yaml'` or errors inside `/opt/ros/humble` | Run pytest from the repository folder, so it reads `pyproject.toml`, which blocks the ROS plugins. If a newer ROS adds another plugin, run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest`. |
| `pip install` downloads several GB of CUDA libraries on Linux | torch was installed from PyPI instead of the CPU index. Uninstall it and run the `--index-url .../whl/cpu` line first (Step 3). |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell's execution policy. Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
| `ModuleNotFoundError: No module named 'trustmap'` | Run `pip install -e .` inside the activated environment, and run commands from the repository folder. |
| `ign: command not found` | Gazebo Fortress is not installed, or ROS is not sourced (Step 6). |

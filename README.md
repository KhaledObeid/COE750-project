# Should the Robot Trust Its Map?

COE750 reinforcement learning course project (LAU, Fall 2026), Khaled Obeid. A robot searches a five-room house for a target object. A semantic prior map claims one room with a confidence c; the map is wrong a controlled fraction of the time (corruption ρ) and its confidence may be miscalibrated (κ). We test whether a PPO policy learns the right amount of trust in the map, measured against an exact value-iteration optimum. Training and every reported trust result run in our own 2D floor-plan simulator. Gazebo Fortress with Nav2 then executes the same decisions with a real navigation stack, to check that they can be carried out physically; this is not policy transfer or sim-to-real, since the decisions are identical by design and what Gazebo adds is the end-to-end driving row.

Every design decision and its reason is in `docs/DECISIONS.md`; current progress is in `docs/STATUS.md`.

Evidence of agent behavior: 10 hand-picked Gazebo episodes of PPO-Conf with an overhead video and a side panel (what the robot is told, what is hidden from it, each decision against the optimum), for example [a success after a wrong low-confidence claim](results/demo/200000_1/video.mp4) and [a failure](results/demo/200000_11/video.mp4); the full list is in [results/demo/README.md](results/demo/README.md). 2D animation: [results/demo/demo_2d.gif](results/demo/demo_2d.gif). These are illustrations, not reported results.

## Names used in this repository

The code, the results folders and the docs use short labels. The report gives each one a descriptive name the first time it appears and uses the label alone after that.

| Label | Descriptive name | What it is |
|---|---|---|
| E0 | Optimum check | Tabular Q-learning with exploring starts on 20 fixed episode setups must reach the value-iteration optimum (`trustmap/e0.py`, `results/e0/`) |
| E1 | Main comparison | Regret of every agent and baseline on 5,000 test episodes at each ρ = 0, 0.2, 0.4, 0.6, 0.8, plus the extra rows (λ = 0 and 1, uniform placement, ProcTHOR-10K) (`e1.py`, `results/e1/`) |
| E2 | Trust-threshold analysis | How often the first search is the claimed room, against c − c* (`e2.py`, `results/e2/`) |
| E3 | Calibration study | PPO-Conf trained at κ = 0.5, 1 and 3, each tested at κ = 0.5, 1 and 3 (the 3 × 3; κ = 0.5 added by Q24), with Bayes-nominal and Bayes-calibrated (`e3.py`, `results/e3/`) |
| Gazebo evaluation | — | The same decisions driven by Nav2 in Gazebo, two houses at ρ = 0.4 (`results/gazebo/`) |
| H1 | Trust beats both extremes | PPO-Conf's regret is never above PPO-NoPrior's, while the greedy follower and PPO-Binary rise above it beyond some ρ* (tested in E1) |
| H2 | Trust switches at c* | PPO-Conf's rate of following the claim jumps at c = c*, whatever the distance (tested in E2) |
| H3 | Calibration must match | PPO-Conf has low regret when training and test κ match and higher regret when they differ; Bayes-nominal is hurt at test κ = 3 (tested in E3) |
| H4 | Map helps weak habits more | The PPO-NoPrior minus PPO-Conf gap is larger for weak-habit targets (E1 split by target); the "H4 check" is an analysis done after seeing H4 |
| C1–C3 | Contributions | C1 benchmark, C2 learned trust measured against the optimum, C3 calibration (report, Introduction) |

Agents and baselines:
- **PPO-Conf** ("confidence"): PPO that sees the claimed room and its confidence c.
- **PPO-Binary**: sees the claimed room, with c always set to 0.
- **PPO-NoPrior** ("no prior map"): sees no map at all, only distances, searched flags and habit weights.
- **Random**: picks any unsearched room.
- **Nearest-unexplored**: goes to the nearest unsearched room.
- **Greedy map follower**: always searches the claimed room first.
- **Bayes-nominal**: the exact optimum with c taken as the true reliability.
- **Bayes-calibrated**: the same as Bayes-nominal, but it first fits κ from data.

Symbols:
- **ρ (corruption)**: on average, how often the map's claim is wrong.
- **r**: the map's true reliability in one episode, hidden from the agents.
- **κ (calibration factor)**: distorts the displayed confidence, c = σ(κ · logit r). κ = 1 is honest, κ = 3 is overconfident (a true 0.6 is shown as 0.77) and κ = 0.5 is underconfident (a true 0.6 is shown as 0.55).
- **c**: the displayed confidence.
- **λ**: the chance that the claimed room is drawn uniformly instead of from habit.
- **c***: the confidence above which the optimum searches the claimed room first.
- **ρ***: the corruption level above which a method becomes worse than ignoring the map.
- **L**: the training length, 3M = 3 million decisions.

Metrics:
- **Regret**: meters lost against the exact optimum, judged per decision.
- **House-width**: the longest planned distance in a house, the unit of the reward.
- **First-decision success**: the first room searched holds the object.
- **t-interval**: a 95% confidence interval from Student's t distribution over training seeds.
- **Wilson interval**: a 95% confidence interval for a proportion.

Technical abbreviations:
- **PPO**: proximal policy optimization.
- **MDP**: Markov decision process.
- **GAE**: generalized advantage estimation.
- **SB3**: Stable-Baselines3.
- **A\***: a best-first shortest-path search.
- **ROS 2**: Robot Operating System 2.
- **Nav2**: the ROS 2 navigation stack.
- **SDF**: Simulation Description Format.
- **AMCL**: adaptive Monte Carlo localization, not used here.
- **ProcTHOR-10K**: a public dataset of 10,000 generated houses.

References to the docs:
- **"Point 7b"**: a section of `docs/DECISIONS.md` (Points 1–11).
- **"Q15"**: an entry in `docs/OPEN_QUESTIONS.md`.
- **"v1"**: the earlier results at git tag `v1-1M-results`.

## Install

**Setting up on a new computer:** [SETUP.md](SETUP.md) gives the full step-by-step setup for Linux and Windows, a quick check that the setup works, the optional Gazebo and report builds, common problems, and a table of every required version (Python packages and system software). The short version follows.

The 2D simulator, training and experiments are pure Python on CPU and run on Ubuntu and Windows. The versions used for the reported results are pinned in `requirements.txt` and need Python 3.12 or newer (numpy 2.5.5 requires it; the results were produced with Python 3.14). Ubuntu 22.04 ships Python 3.10, so install 3.12 or newer first, for example from the deadsnakes PPA, and create the virtual environment with it.

```bash
python3.12 -m venv .venv                      # any Python 3.12 or newer; Windows: py -3.12 -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # Linux only: CPU build of PyTorch
pip install -r requirements.txt
pip install -e .
```

**Two Python levels.** Training, evaluation, figures and tests run in a virtual environment with Python 3.12 or newer and the pinned `requirements.txt`. The Gazebo runner instead runs under ROS 2 Humble's own Python 3.10, which needs only numpy (apt's 1.21.5) and finds the `trustmap` code through `PYTHONPATH` (set by `gazebo/run_house.sh`); the trained policy is exported to plain numpy weights for it. This is why `pyproject.toml` declares Python 3.10 or newer and numpy as its only hard dependency, while `requirements.txt` pins Python 3.12+ packages.

The Gazebo part needs Ubuntu 22.04 with ROS 2 Humble, Gazebo Fortress and `sudo apt install ros-humble-ros-gz ros-humble-navigation2 ros-humble-nav2-bringup`. It runs under ROS's own Python (`/usr/bin/python3`, 3.10), which needs only numpy: the trained policy is exported to plain numpy weights for it.

## Reproduce the results

Each command writes its results files under `results/` and redraws its figures into `results/figures/` (PDF for the report, PNG for slides). Commands with `--figures-only` redraw from the saved results without recomputing anything.

```bash
python -m trustmap.pool                      # 1. house pools: 5,000 train / 200 validation / 200 test (about 10 min on 8 cores)
python -m trustmap.plot_house 0 1 2 3        #    look at houses (seed 0 is the development house)
python -m trustmap.train --variant noprior --seed 0 --total-decisions 5000000 --out runs_pilot
python -m trustmap.pilot                     #    training-length pilot (Q17a): L = 3M by the rule -> results/pilot/
python -m trustmap.train_all --workers 7     # 2. all reported policies at L: 15 main runs + 5 at kappa 0.5 + 5 at kappa 3 + 3 uniform-placement runs
python -m trustmap.learning_curves           #    learning curves of the 28 runs from their validation curves (7d) -> results/training/
python -m trustmap.e0                        # 3. E0: tabular Q-learning (exploring starts) reaches the optimum -> results/e0/
python -m trustmap.e1                        # 4. E1 + H1/H4: main comparison across rho, uniform row,
                                             #    final-checkpoint row at rho = 0.4 (Q17b)          -> results/e1/
python -m trustmap.e2                        # 5. E2 + H2: follow rate against each episode's c*  -> results/e2/
python -m trustmap.e3                        # 6. E3 + H3: calibration 3 x 3 with Bayes-calibrated (fits kappa_hat first) -> results/e3/
python -m trustmap.e1 --condition lam0 lam1  #    lambda sensitivity row (evaluation only, Q10)    -> results/e1/table.csv
python -m trustmap.h4_check                  #    H4 check (post hoc): gap by habit x claimed room  -> results/e1/h4_check.csv
pip install prior==1.0.3                     #    ProcTHOR-10K row (no training; needs internet once to fetch the dataset):
python -m trustmap.procthor convert          #    100 five-room houses on our grid                   -> data/procthor/, results/procthor/houses.png
python -m trustmap.procthor evaluate         #    15 main policies + baselines                      -> results/procthor/table.csv
python -m trustmap.procthor_check           #    conversion check against ProcTHOR's own data     -> results/procthor/conversion_check.csv
python -m trustmap.report_tables            #    LaTeX tables for the report from the CSVs above  -> report/tables/
python -m trustmap.gazebo_render            #    Gazebo renders of a house and the robot for the report (needs Gazebo) -> results/figures/
python -m trustmap.report_figures           #    report illustrations: house and search, observation, map model, demo screenshot, Gazebo (needs ffmpeg) -> results/figures/
python report/figures/variable_hierarchy.py report/figures  #    report diagram of how the episode variables depend on each other
python -m trustmap.markov_gap               #    diagnostic of the v1 observation (before the start-room flag, Q15) -> results/diagnostics/
```

What is in the repository and what is regenerated: every run folder under `runs/` (`best_model.zip`, `final_model.zip`, `config.json`, `validation_curve.csv`), the house pools in `data/houses/` (they are small: only room types and distance tables; the grids are rebuilt from the seed), and all results files and figures are committed. Not committed: the training logs `runs/*/train.log` (rerun `train_all`), the Gazebo worlds `gazebo/worlds/` (rerun `gazebo_export`), and the raw overhead frames of the demo (deleted after the videos are built).

One training run (3,000,000 decisions, chosen by the pilot) takes about 30 minutes alone (the PPO-NoPrior pilot passed 3M decisions after 29.8 minutes) and 82–93 minutes, median 87, when 7 runs share the CPU (all 28 reported runs, from the `done in` line of each `runs/*/train.log`; Intel Core i5-1035G1, 4 cores, 8 threads). A single run: `python -m trustmap.train --variant conf --seed 0` (variants `conf`, `binary`, `noprior`; options `--kappa`, `--placement uniform`). Each run folder under `runs/` holds `config.json`, the learning curve `validation_curve.csv` and `best_model.zip`, the checkpoint with the lowest validation regret, which is the one evaluated. A quick check of one policy against the baselines on 200 episodes per ρ: `python -m trustmap.evaluate --model runs/conf_kappa1_lam0.5_table_seed0/best_model.zip --variant conf`.

### Gazebo test (E-Gazebo, Point 9e): the same decisions executed by a real navigation stack

```bash
# preparation, in the training environment (minutes)
python -m trustmap.gazebo_export 200000 200001 200002 200003                     # worlds, Nav2 maps, robot, overhead demo camera
python -m trustmap.policy_export --median conf --out gazebo/policies/ppo_conf.npz  # PPO-Conf seed with the median validation regret
python -m trustmap.gazebo_reference                                              # 2D reference of all 200 Gazebo episodes

# the whole evaluation, unattended (about 4-5 hours): 50 episodes x 2 houses x 2 policies, summary, report tables
gazebo/run_evaluation.sh

# one house at a time instead: launches Gazebo + bridge + Nav2 headless, waits for Nav2, runs, shuts everything down
gazebo/run_house.sh 200000 results/gazebo -- --policy gazebo/policies/ppo_conf.npz --policy follower
python -m trustmap.gazebo_summary                                                # both result rows -> results/gazebo/summary.csv

# or by hand, in two terminals:

source /opt/ros/humble/setup.bash
ros2 launch gazebo/launch/house.launch.py house:=200000                         # terminal 1 (add headless:=true for no window)
PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 -m trustmap.gazebo_runner --house 200000 \
    --policy gazebo/policies/ppo_conf.npz --policy follower                     # terminal 2 -> results/gazebo/
```

The runner plays the same 50 episodes per house (ρ = 0.4) for both policies, 100 per policy: episodes 1–25 of a house are its E1 test episodes, episodes 26–50 are drawn by the same recipe with the separate seed 250,000 (Q22). It retries a failed Nav2 goal once and writes both result rows: decision metrics on planned distance, and end-to-end metrics on driven distance (`driven_m`, `overhead`, `nav_failures`). By design ("Cost of a decision") the decision row uses the shared search rules on planned distances, so it re-plays the 2D trust result in Gazebo rather than measuring something new; `gazebo_summary` checks it episode by episode against the 2D reference (column `matches_2d`; the reference itself equals the E1 records on episodes 1–25), which tests the exported numpy policy and the house rebuilt from its seed against the PyTorch policy on the saved pool house. What Gazebo adds is the end-to-end row: driving overhead, Nav2 failures, and whether the virtual camera at the robot's real pose agrees with the search rule (`camera_agrees`). Every proportion is reported with its raw count and a Wilson 95% interval, which covers episode-to-episode chance only (one policy seed runs in Gazebo). The object is placed within 1.4 m of its room's viewpoint while the camera sees 1.5 m, so a robot stopped anywhere within Nav2's 0.10 m goal tolerance still sees it (Q18c). `--spin` makes the robot turn a full circle at every viewpoint; the demo camera streams on `/camera/image`.

### Demo videos (DECISIONS "Demo material"; illustration only, not a reported result)

```bash
python -m trustmap.demo_select                                   # pick about 10 PPO-Conf episodes by a fixed rule -> results/demo/selection.json
gazebo/run_house.sh 200000 results/demo/logs --module trustmap.gazebo_demo -- --selection results/demo/selection.json
#   ... the same for 200001, 200002, 200003
python -m trustmap.demo_video                                    # overhead video + side panel -> results/demo/<house>_<episode>/video.mp4
python -m trustmap.animate_episode --house 200000 --episode 16 --policy gazebo/policies/ppo_conf.npz --out results/demo/demo_2d.gif
```

`results/demo/README.md` lists the selected episodes, the selection rule and what each video shows.

## Run the tests

```bash
python -m pytest
```

This works the same with ROS 2 sourced: `pyproject.toml` blocks the seven ROS pytest plugins (`launch_testing`, `ament_*`), which otherwise fail under the project's Python. All 90 tests should pass with none skipped; tests that need the RL libraries or the built house pools are skipped only when those are missing.

## Code layout

World and rules (shared by the 2D simulator and Gazebo):
- `trustmap/cooccurrence.py`: room types, targets, co-occurrence table (Point 3b)
- `trustmap/house.py`, `trustmap/generator.py`, `trustmap/pool.py`: house data, house generator (rooms, doors, grid, viewpoints, distances, object placement) and the saved pools (Point 3a)
- `trustmap/grid.py`, `trustmap/planning.py`, `trustmap/camera.py`: occupancy grid, A* and the distance table, virtual camera (in 2D the camera only places the object so that "the object is in the chosen room" equals detection; in Gazebo it is evaluated at the robot's real pose)
- `trustmap/episode.py`: episode generation recipe (Point 3c)
- `trustmap/observation.py`: observation rows (5 shuffled rows × 6 features, including the start-room flag of Q15) and comparison-variant masks (Point 4)
- `trustmap/search.py`: room-level search rules: action mask, episode end, reward (Points 5, 6)

Optimum, metrics and baselines:
- `trustmap/optimum.py`: exact optimum by value iteration (160 states), fixed-order return lines and the trust threshold c*
- `trustmap/metrics.py`: success, first-decision success, decision regret (Points 6b, 8b)
- `trustmap/baselines.py`: random, nearest-unexplored, greedy map follower, Bayes-nominal (Point 8d), and Bayes-calibrated for E3 (Q16)
- `trustmap/calibration.py`: fitted kappa for Bayes-calibrated (one-parameter logistic regression, Q16)
- `trustmap/qlearning.py`: tabular Q-learning with exploring starts (Point 8c, Q20)

Learning and experiments:
- `trustmap/env.py`, `trustmap/ppo.py`, `trustmap/train.py`, `trustmap/train_all.py`: Gymnasium environment with action masks, MaskablePPO settings, training (Point 7)
- `trustmap/pilot.py`: the training-length rule applied to the PPO-NoPrior pilot (Q17a)
- `trustmap/learning_curves.py`: learning curves of the 28 runs, validation regret against decisions trained, mean and 95% t-interval over seeds (Point 7d)
- `trustmap/evaluation.py`, `trustmap/experiments.py`: paired evaluation on the fixed test set, saved records, confidence intervals (Point 9b)
- `trustmap/e0.py` to `trustmap/e3.py`: one command per experiment (Points 8c, 9a-9d, 10a); `trustmap/evaluate.py`: quick check
- `trustmap/h4_check.py`: H4 check, an analysis done after seeing the H4 result (DECISIONS "Two last analyses")
- `trustmap/procthor.py`, `trustmap/procthor_check.py`: ProcTHOR-10K row (conversion onto our grid, evaluation without training) and its conversion check
- `trustmap/report_tables.py`: the report's LaTeX tables from the results files (Point 11a)
- `trustmap/report_figures.py`: the report's illustration figures (a house and one episode played by PPO-Conf and the greedy follower, the observation with the variant masks, the map's error model, a Gazebo demo screenshot with the driven trail, the Gazebo house and robot); illustrations, not result rows (Point 11a)
- `trustmap/gazebo_render.py`: renders test house 200,002 and a close view of the robot headlessly in Gazebo, for the report (Point 11a)
- `trustmap/markov_gap.py`: diagnostic of the v1 observation, which did not show which searched room was the start room; it motivated the start-room flag (`docs/OPEN_QUESTIONS.md` Q15; `tests/test_markov.py` now checks that the observation determines the optimal room at every decision)

Gazebo:
- `trustmap/gazebo_export.py`: SDF world, Nav2 map and robot from a generated house
- `trustmap/policy_export.py`: numpy copy of a trained policy for ROS's Python
- `trustmap/gazebo_runner.py`, `gazebo/launch/house.launch.py`, `gazebo/config/`, `gazebo/run_house.sh`: runner, launch file, bridge and Nav2 settings, unattended run of one house
- `trustmap/gazebo_reference.py`: 2D reference of every Gazebo episode (Q22)
- `trustmap/gazebo_summary.py`: the two Gazebo result rows from the runner's per-episode files, with raw counts and Wilson intervals
- `gazebo/run_evaluation.sh`: the whole 200-episode Gazebo evaluation in one command
- `trustmap/demo_select.py`, `trustmap/gazebo_demo.py`, `trustmap/demo_video.py`: demo episode selection, recording in Gazebo, video with side panel

Other: `trustmap/animate_episode.py` (2D episode animation, the backup demo: `python -m trustmap.animate_episode --house 200000 --episode 1 --policy follower --out demo.gif`), `trustmap/plot_house.py` (house plots), `trustmap/smoke_houses.py` (stand-in houses for debugging only), `report/` (IEEE LaTeX report), `tests/`.

## Limitations

All training and test houses come from one generator family (two zones of parallel room strips joined by a door tree), and the policy sees a house only through its normalized distances, so the claim that it generalizes to unseen houses rests on the ProcTHOR-10K row (houses from another generator), not on the count of 5,000 training houses. The co-occurrence table of where objects usually are is hand-set; the uniform-placement row, where the table is replaced by ones, is the evidence that the trust result does not depend on it. The map's error model (Beta reliability, λ mixture, table) is ours, so the conclusions hold for this error model.

## License and acknowledgements

MIT license (`LICENSE`). This project uses Stable-Baselines3 and sb3-contrib, Gymnasium, PyTorch, ROS 2, Nav2 and Gazebo, and, for the ProcTHOR-10K row, the ProcTHOR-10K dataset (Deitke et al., NeurIPS 2022) loaded with AI2's `prior` package. The AI assistant Claude (Anthropic) was used to support software development and to help edit the written material. The author reviewed and verified all AI-assisted output and takes full responsibility for the code, results and report.

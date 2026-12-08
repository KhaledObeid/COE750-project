# STATUS

Written by Claude Code only. Updated at the end of every coding session.

## Results in two minutes (2026-11-21, after the Q15–Q21 rerun)

All 21 locked runs were retrained with the 5 × 6 observation (Q15) to L = 3M decisions (Q17a), and every 2D experiment was rerun on the 5,000-episode test set (9b). Regret is in meters above the exact value-iteration optimum, as the mean ± 95% t-interval over training seeds. Baselines have no interval because they are fixed rules on the same paired episodes (Q19b). Figures are in `results/figures/` (PNG and PDF) and report tables in `report/tables/`. The v1 results (1M decisions, 5 × 5 observation) are at git tag `v1-1M-results`; the last section below lists what changed.

**Training length (Q17a; `results/pilot/`, figure `pilot_noprior`).** The PPO-NoPrior seed 0 pilot ran to 5M decisions. By the rule (mean of the 10 checks in (L − 500k, L] less than 0.05 m below the mean of the 10 checks before them), 2M is not flat (drop 0.098 m) and 3M is flat (−0.035 m), so L = 3M. A run stops at 3,014,656 decisions (184 rollouts).

**E0 (Q20; exploring starts, 20 configurations, `results/e0/`).** After 50,000 episodes the largest |Q − Q*| over all reachable states is 0.029 ± 0.005 house-widths (worst configuration 0.063). Greedy room agreement is 0.982 over all decision states strictly and 0.991 with the 0.01 tie tolerance. First-room agreement is 0.95: one configuration out of 20 is a near-tie (Q* gap 0.017, just outside the tolerance).

**H1 (PPO-Conf beats ignoring the map and blindly following it): supported.** E1 regret, `e1_regret`:

| ρ | Random | Nearest | Follower | NoPrior | Binary | Conf |
|---|---|---|---|---|---|---|
| 0 | 13.68 | 7.59 | 0.00 | 7.18 ± 0.11 | 0.99 ± 0.08 | 0.01 ± 0.00 |
| 0.2 | 11.90 | 5.76 | 0.71 | 5.07 ± 0.03 | 0.50 ± 0.03 | 0.18 ± 0.00 |
| 0.4 | 9.86 | 3.84 | 2.01 | 3.00 ± 0.07 | 0.53 ± 0.01 | 0.39 ± 0.01 |
| 0.6 | 8.90 | 2.61 | 3.84 | 1.70 ± 0.05 | 1.11 ± 0.03 | 0.46 ± 0.02 |
| 0.8 | 8.81 | 2.50 | 6.57 | 1.50 ± 0.03 | 2.83 ± 0.06 | 0.59 ± 0.02 |

Bayes-nominal is 0 at every ρ (it is the optimum when κ = 1). Conf is below NoPrior at every ρ and below the follower at every ρ > 0. The follower crosses NoPrior between ρ = 0.4 and 0.6, and Binary crosses it between 0.6 and 0.8.

**Checkpoint row (Q17b; `results/e1/final_checkpoint.csv`, `tab_checkpoint`).** At ρ = 0.4, the final checkpoint minus the selected one is −0.01 ± 0.02 (Conf), −0.00 ± 0.02 (Binary) and −0.01 ± 0.10 m (NoPrior). Checkpoint selection does not change the result.

**H2 (trust switches at c*): partly supported.** E2 (`e2_trust`; 25,000 episodes, 1,911 without a c*, median c* 0.46): PPO-Conf follows the claim at a rate of 0.41 when c − c* = −0.075, 0.53 at −0.025, 0.70 at +0.025 and 0.81 at +0.075, reaching 0.97 by +0.175. The switch is centred on c* but is a smooth ramp about ±0.15 wide rather than the optimum's step. Some distance dependence remains: at −0.025, far claims are followed at 0.64 against 0.41 for near ones. Binary's follow rate is flat at about 0.62 against c, and flat within ±0.15 of c* (0.53–0.63), but over the whole plotted range it rises from 0.26 at c − c* = −0.475 to 0.91 at +0.475 (`results/e2/follow.csv`, panel a). c* depends on distance and habit, which Binary sees, so its curve against c − c* cannot be flat; H2's "PPO-Binary (flat)" holds only near zero, and the report must say so.

**H3 (calibration mismatch costs regret): supported; E3 is now 3 × 3 (Q24, 2026-12-06).** PPO-Conf trained at κ = 0.5, 1 and 3 (5 seeds each; κ = 3 topped up from 3 seeds), each tested at κ = 0.5, 1 and 3, `e3_calibration`, regret averaged over ρ = 0.2–0.8:

| | test κ = 0.5 | test κ = 1 | test κ = 3 |
|---|---|---|---|
| PPO-Conf, train κ = 0.5 | 0.40 | 0.58 | 1.39 |
| PPO-Conf, train κ = 1 | 0.53 | 0.41 | 0.75 |
| PPO-Conf, train κ = 3 | 0.75 | 0.56 | 0.49 |
| Bayes-calibrated, κ̂ = 0.503 / 1.006 / 3.018 | 0 when κ̂ matches the test κ, 0.17–1.36 otherwise | | |
| Bayes-nominal | 0.17 | 0 | 0.67 |

The matched policy is the best PPO policy at every test κ; the cost of a mismatch grows with its size (train 0.5, test 3: 2.18 m at ρ = 0.6). The κ = 3 numbers barely moved with 5 seeds (matched 0.50 → 0.49). New and to be stated plainly: at test κ = 0.5 Bayes-nominal (0.04–0.41 m) beats every PPO policy at every ρ, including the matched one (0.19–0.57 m), because κ = 0.5 pulls c towards 0.5 without crossing it, so taking c at face value changes few decisions. As before, Bayes-nominal also beats PPO at test κ = 3 for ρ ≤ 0.4. κ = 0.5 was added after H3 was stated, so H3 is judged on the κ ∈ {1, 3} cells; the report says so.

**More test houses (Q25, 2026-12-06; `results/e1/extra_houses_*`, first row of `tab_e1_rows`).** Across the 200 test houses the house-to-house 95% range of PPO-Conf's regret is ±0.02–0.03 m and the closest H1 gap (Binary − Conf at ρ = 0.4, 0.14 ± 0.03 m) is about four times its range. On 1,000 further unseen houses (seeds 200,200–201,199, 25,000 episodes per ρ, evaluation only) PPO-Conf gets 0.01, 0.20, 0.38, 0.46 and 0.61 m (at most 0.02 m from the 200-house values), the other PPO variants move at most 0.10 m, and both crossovers stay in the same intervals.

**Media (2026-12-06; `media/README.md`, built by `python -m trustmap.media`).** 31 files, 5.3 MB: the world, training and result figures, four 2D clips (MP4, GIF, last frame) picked by written rules (E1 four agents on one episode; E2 low against high confidence; E3 overconfident and underconfident maps played by the three training κ), and three Gazebo demo videos with robot-camera stills. Illustrations, not result rows.

**H4 (the map helps more for weak-habit targets; locked, reported as the numbers show): not supported at ρ ≥ 0.4.** The NoPrior − Conf gap (`h4_habit_gap`), weak against strong habit: ρ 0: 7.49 ± 0.21 vs 6.85 ± 0.08; 0.2: 5.06 ± 0.05 vs 4.70 ± 0.03; 0.4: 2.50 ± 0.07 vs 2.71 ± 0.07; 0.6: 0.99 ± 0.05 vs 1.49 ± 0.11; 0.8: 0.59 ± 0.06 vs 1.24 ± 0.04. The predicted direction holds only at ρ ≤ 0.2 and is reversed at ρ ≥ 0.4.

**H4 check (post hoc, done after seeing H4; `results/e1/h4_check.csv`, `h4_check`).** Strong against weak habit, gap in meters:

| ρ | claim on habit room | claim elsewhere |
|---|---|---|
| 0.4 | 0.45 ± 0.05 vs 1.42 ± 0.06 | 4.37 ± 0.10 vs 4.61 ± 0.18 |
| 0.6 | 0.59 ± 0.09 vs 0.53 ± 0.05 | 2.17 ± 0.14 vs 1.96 ± 0.08 |
| 0.8 | 1.86 ± 0.07 vs 0.63 ± 0.09 | 0.74 ± 0.05 vs 0.50 ± 0.06 |

At ρ = 0.4 the gap is smaller for strong-habit targets within both claim types, so the overall reversal there comes from the mix: 58% of strong-habit episodes have a claim on another room (large gap), against 34% of weak-habit ones. At ρ = 0.6 the two are close within both types. Only at ρ = 0.8 does the proposed mechanism ("a low-confidence claim on the habit room tells PPO-Conf *probably not here*") show clearly, at 1.86 against 0.63 on habit-room claims.

**ProcTHOR-10K row (no training; 100 houses reconverted with the 1.4 m placement radius, Q18c; same houses, none skipped; conversion check passes on all 100, with 402 openings and 0 failures).** PPO-Conf: 0.02, 0.28, 0.48, 0.58 and 0.74 m (ρ = 0 … 0.8). NoPrior: 7.16, 4.99, 3.13, 2.00 and 1.92 m. As in E1, the follower crosses NoPrior between ρ = 0.4 and 0.6, and Binary between 0.6 and 0.8.

**λ row (evaluation only).** PPO-Conf: 0.01, 0.19, 0.40, 0.46 and 0.60 at λ = 0; 0.01, 0.18, 0.37, 0.45 and 0.57 at λ = 1. Both crossovers are unchanged in both rows.

**Uniform placement row (PPO-Conf, 3 seeds).** 0.01, 0.19, 0.36, 0.36 and 0.53. The follower crosses Nearest between ρ = 0.4 and 0.6.

**Gazebo (9e, Q18b; run 2026-11-21, 222 min; `results/gazebo/summary.csv`, `tab_gazebo`).** The same decisions executed by a real navigation stack, in houses 200,000 and 200,001 at ρ = 0.4, with 50 episodes per house: E1 episodes 1–25 plus 25 extras with seed 250,000 (Q22). That gives 100 episodes per policy. The retrained PPO-Conf is the median-validation seed 3. Proportions are given with raw counts and Wilson 95% intervals, which cover episode chance only, since one policy seed runs in Gazebo.

| | success | SPL | regret (m) | first-decision success | planned (m) | same as 2D | driven (m) | overhead | Nav2 failures / goal | end-to-end success | camera agrees |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO-Conf | 91/100 [0.84, 0.95] | 0.734 | 0.44 | 46/100 | 11.37 | 100/100 | 11.52 | +1.4% | 3/180 | 88/100 [0.80, 0.93] | 100/100 |
| Follower | 82/100 [0.73, 0.88] | 0.649 | 2.31 | 49/100 | 11.79 | 100/100 | 11.98 | +1.6% | 4/184 | 78/100 [0.69, 0.85] | 100/100 |

Every Gazebo decision equals the 2D reference decision (200/200). The camera agreed with the search rule in every episode, so the v1 range-edge miss is gone with the 1.4 m placement radius (Q18c). Each of the 7 end-to-end losses (3 PPO-Conf, 4 follower) is an episode with one failed Nav2 goal, all in house 200,000 (PPO-Conf episodes 6, 9 and 24; follower episodes 9, 15, 24 and 37); house 200,001 had none. The v1 Gazebo rows are at the tag only; the files the script moved aside are in `results/gazebo/previous/` (empty, because the v1 files had already been removed from the tree).

**Demo set (re-recorded 2026-11-21 with the retrained PPO-Conf, same rule; `results/demo/README.md`).** 10 Gazebo episodes at ρ = 0.4: 8 successes (200,000 episodes 0 and 1; 200,001 episodes 1 and 2; 200,002 episodes 1 and 2; 200,003 episodes 1 and 12) and 2 failures (200,000 episodes 11 and 18). The outcomes and regrets match the 2D selection, and the camera saw the object in all 8 successes, including 200,001 episode 1, the v1 range-edge miss, which the 1.4 m placement radius fixes. Each has an MP4, an `episode.json`, and for successes a robot-camera still. The 2D GIFs show 200,000 episode 16 (Q23 rule): PPO-Conf finds the book after 5.9 m planned, and the follower fails after 18.1 m. These are illustrations, not result rows.

**What changed against `v1-1M-results`.** No hypothesis changed direction. (1) H1: every crossover is in the same interval in E1, both λ rows, the uniform row and ProcTHOR. Conf's regret is 0.02–0.06 m lower at ρ > 0, and the intervals are about half as wide. (2) H2: same ramp. Binary's follow rate no longer rises with c − c*. (3) H3: same 2×2 pattern. The train-κ = 3 policy at test κ = 1 is now nominally worse at every ρ, not only at ρ ≥ 0.6, but at ρ ≤ 0.4 the difference is inside the intervals. Bayes-nominal still wins at test κ = 3 for ρ ≤ 0.4. Bayes-calibrated is new. (4) H4: same reversal at ρ ≥ 0.4. The H4 check changed at ρ = 0.4. In v1 the gap on claims elsewhere was larger for strong habit (4.42 vs 3.97), and the reversal was attributed to those claims; now it is slightly smaller (4.37 vs 4.61), so the ρ = 0.4 reversal is a composition effect. At ρ = 0.6 habit-room claims moved from equal (0.77 vs 0.77) to 0.59 vs 0.53. The ρ = 0.8 mechanism is unchanged. (5) Gazebo: v1 ran 20 episodes per house and policy (decision success 0.95 Conf, 0.70 follower); now 50 per house: 0.91 and 0.82. The episode sets differ (episodes 21–50 are new), and Wilson intervals overlap with v1. Every decision still equals 2D, and the camera miss is gone.

**Surprising or broken.** (1) H4 is reversed at ρ ≥ 0.4. (2) Bayes-nominal beats PPO under κ = 3 at low ρ, and under κ = 0.5 at every ρ. Nothing is broken.

## Code state

All eleven points and Q15–Q21 are implemented. Q15: start-room flag, 30 numbers, never masked. Q16: `trustmap/calibration.py` and `BayesCalibrated`. Q17a: `trustmap/pilot.py`, L in `train.py`. Q17b: the E1 final-checkpoint condition. Q18b: Gazebo 50 per house, `gazebo_reference.py`, Wilson intervals, `gazebo/run_evaluation.sh`. Q18c: 1.4 m placement radius. Q20: exploring starts. Q18a/Q21 wording: README and `report/main.tex`. 7d learning curves: `trustmap/learning_curves.py` (figure `learning_curves`, `results/training/learning_curves.csv`). Report tables: `report_tables.py` writes only the table bodies; captions and labels are in `report/main.tex`. Install needs Python 3.12 or newer (README, `requirements.txt`; `pyproject.toml` stays at 3.10 because the Gazebo side imports the package under ROS's Python 3.10). 91 pytest tests pass (`.venv`, also with ROS sourced); the Markov third-decision test now passes as a normal test. Committed: the 21 runs (best/final model, config, validation curve), all 2D results, figures and tables, the Gazebo policy export and 2D reference.

OPEN_QUESTIONS: Q22 (Gazebo episodes 26–50), Q23 (GIF rule), Q24 (κ = 0.5 training, E3 3 × 3, 28 runs; overrides the 9d rejection of Option C) and Q25 (1,000 extra test houses, evaluation only) were decided by Khaled in Claude Code sessions and need to be recorded in DECISIONS by the RL chat.

## Next coding step

Nothing left to code. The final submission pass is done (2026-12-08): Phase 1 and Point 11e are committed and pushed, the clean-clone check passed. Khaled submits the repository link; the zip was deleted, and the slide deck was removed from the repository (Khaled submits it separately). The slides stay as presented (11e): slide 11 still says "≈ 1.5 h on one CPU core" (measured: 30 min alone, 82–93 min with 7 at once), "metres" stays on slides 5 and 13 and in the speaker notes, and slide 15's chart has no intervals (`results/figures/e1_regret_slide.png` is unused). Q22–Q25 still need to be recorded in DECISIONS by the RL chat.

Known layout issue of the 14-page PDF: after 11e and O1–O3 the floats sit about one page after their first mention (Fig. 11 is first cited on page 9 and printed on page 12). Changing the float specifiers to `[!t]` was tried and made it worse (two overfull boxes), so the placement was left as it is.

## Point 11e checks (2026-12-08)

R1–R12 applied in `report/main.tex` (commits 1ccd64c, 6de4b6a, 915a2a1), PDF rebuilt (780b999). The PDF was 15 pages after R1–R12, so all three optional cuts O1, O2 and O3 were applied: 14 pages. No undefined references or citations, no "??", no overfull boxes (`latexmk` log); the abstract is 199 words (`pdftotext`, between "Abstract—" and "Index Terms"); the code footnote URL is a link annotation (`pdfinfo -url`).

Every number in the new text and its source:

- R1 (abstract): within 0.6 m of the optimum, Table IV (PPO-Conf at most 0.59 m); about 14 m, mean search distance D = 14.4 m; map wrong 80% of the time and the 40–60% switch, Table IV crossover; 100 ProcTHOR houses, Table V (`results/procthor/table.csv`); 88/100, Table VII (`results/gazebo/summary.csv`); 0.75 → 0.49 m and the planner at the optimum, Table VI (test κ = 3; Bayes-calibrated, κ̂ = 3.02, 0.00 m).
- R3 (why RL), R11 (future work moved): no numbers.
- R6: 3,014,656 decisions = 184 × 16,384 (`train.py`, Facts below); 1.6–2.1M episodes (episode bounds below); CPU, OS and library versions (Facts below: `lscpu`, `system_info.txt` in all 28 checkpoints); 30 min alone and 82–93 min with 7 at once (pilot curve, `runs/*/train.log`); Gazebo Fortress 6.18, Nav2 1.1.20 (`dpkg`).
- R7: 0.35M, 0.75M, 1.25M, 1.35M, 0.85M, 0.25M (sample-efficiency table below); seed spreads 0.30–0.39, 0.89–0.94, 3.51–3.59 m (seed spread below).
- R9 (H3 verdict): Table VI; Bayes-nominal 0.08 / 0.04 / 0.15 / 0.41 m against the best PPO 0.19 / 0.39 / 0.46 / 0.57 m at κ = 0.5, and 0.13 / 0.31 against 0.22 / 0.44 at κ = 3.
- R10 (Discussion): 50,000 episodes (E0 below); 1.25M decisions and 0.7–0.9M episodes (1.25M / 1.87 to 1.25M / 1.43, episode bounds below); 30 inputs (5 × 6 observation); seeds within 0.1 m (largest spread 0.092 m, seed spread below); 0.01 m (Table III); 0.90 at ρ = 0.8 (Table IV, optimum 0.902); 7 failed goals in one house (Gazebo failures below); v1 at 1M decisions, 0.3–11% and 0.07 m (`results/diagnostics/markov_gap.csv`, v1 below); 0.43 → 0.39 m (v1 below).

Clean-clone check: GitHub HEAD 780b999 cloned into an empty folder, fresh venv (Python 3.14.6), installed exactly as the README says (CPU torch index, `-r requirements.txt`, `-e .`). 91 tests pass (100 s). `trustmap.evaluate` on `runs/conf_kappa1_lam0.5_table_seed0/best_model.zip` gives the same numbers as the working repository (ρ = 0.8: PPO-Conf 0.609 m, follower 6.756 m). `trustmap.report_tables` regenerated into a separate folder: all six tables byte-identical to `report/tables`. The clone stayed clean (`git status`).

Submission zip (built, checked, then deleted at Khaled's request; the deck has since left the repository): `git archive --format=zip --prefix=COE750-project/ HEAD` → `submission/COE750-project-code.zip`, 82,321,346 bytes (79 MB; 89.4 MB unpacked), 488 files, `unzip -t` reports no errors. It holds all 28 `best_model.zip` and `final_model.zip`, the report PDF, the slide deck and the media; no `.venv`, `runs_v1` or train logs. Being a copy of the committed tree, it also contains `CLAUDE.md` and `docs/`. The largest part is `results/e1` (43.5 MB, mostly the five `extra_houses_rho*.npz`).

## Facts for the final revision

Measured on 2026-12-08 from files in the repository; nothing was retrained or re-evaluated.

**Machine and software of the reported runs.** Intel Core i5-1035G1 @ 1.00 GHz, 4 cores, 8 threads; Ubuntu 22.04.5 LTS, Linux 6.8.0-149 (`lscpu`, `lsb_release`). All 28 checkpoints record the same versions: Python 3.14.6, Stable-Baselines3 2.9.2, PyTorch 2.15.0+cpu (no GPU), NumPy 2.5.5, Gymnasium 1.4.0, Cloudpickle 3.1.3 (`system_info.txt` inside `runs/*/best_model.zip`). sb3-contrib 2.9.2 (`requirements.txt`, installed venv). Gazebo side: ROS 2 Humble, Gazebo Fortress 6.18.0, ros-gz 0.244.26, Nav2 1.1.20, ROS Python 3.10.12 with numpy 1.21.5 (`dpkg`, `SETUP.md`).

**Training time per run.** 3,014,656 decisions (184 rollouts of 16,384). With 7 runs at once on the 8 threads: 81.4–93.4 min, median 87.0, mean 86.9, over all 28 runs (`done in` line of `runs/*/train.log`, local only, not in git). Alone: the PPO-NoPrior pilot passed 3M decisions at 29.8 min and 5M at 49.7 min (`runs_pilot/noprior_kappa1_lam0.5_table_seed0/validation_curve.csv`, column `minutes`).

**Sample efficiency** (`runs/*/validation_curve.csv`, mean validation regret over seeds at each 50k check; "final" is the mean at the 3M check):

| Runs | Seeds | Mean at 0.5M (m) | Final (m) | First check within 10% of final |
|---|---|---|---|---|
| PPO-Conf, κ = 1 | 5 | 0.443 | 0.344 | 1.25M (0.376 m) |
| PPO-Binary | 5 | 1.068 | 0.906 | 0.75M (0.997 m) |
| PPO-NoPrior | 5 | 3.857 | 3.531 | 0.35M (3.846 m) |
| PPO-Conf, κ = 0.5 (E3) | 5 | 0.435 | 0.348 | 1.35M (0.382 m) |
| PPO-Conf, κ = 3 (E3) | 5 | 0.510 | 0.402 | 0.85M (0.425 m) |
| PPO-Conf, uniform placement | 3 | 0.288 | 0.282 | 0.25M (0.290 m) |

**Seed spread of validation regret** (same files; final = value at the 3M check, best = lowest check, which is the selected checkpoint): PPO-Conf final 0.302–0.394 m (seeds 1 and 2), best 0.296–0.334; PPO-Binary final 0.889–0.936 (seeds 3 and 2), best 0.852–0.899; PPO-NoPrior final 3.508–3.594 (seeds 0 and 1), best 3.351–3.476; κ = 0.5 final 0.328–0.367, best 0.289–0.329; κ = 3 final 0.390–0.415, best 0.353–0.380; uniform final 0.269–0.306, best 0.221–0.236.

**Decisions per episode and training episodes.** Not logged during training (the train logs hold only validation lines and no Monitor files were written). Bounds from the logged first-decision success f1 of the greedy policy, averaged over all validation checks: decisions per episode lie between f1 + 2(1 − f1) and f1 + 3(1 − f1), so 1.43–1.87 for PPO-Conf (≈ 1.6M–2.1M training episodes per run), 1.55–2.11 for PPO-Binary (1.4M–1.9M), 1.74–2.47 for PPO-NoPrior (1.2M–1.7M); the E3 and uniform runs match PPO-Conf (1.6M–2.1M). The only direct count: PPO-Conf in Gazebo at ρ = 0.4 made 1.80 decisions per episode (46 / 28 / 26 episodes with 1 / 2 / 3 decisions), the follower 1.84 (`results/gazebo/house_*.csv`, column `decisions`). An exact count needs a replay of the training draw, which was not done.

**Policy entropy.** Not available: no train log or checkpoint contains it (SB3's logger output was not saved).

**E0.** 20 configurations (ρ = 0.2, 0.4, 0.6, 0.8, 5 each), 50,000 Q-learning episodes per configuration with checks at 500, 1k, 2k, 5k, 10k, 20k and 50k, ε = 0.2 with exploring starts (`trustmap/e0.py` `CHECKPOINTS`, `results/e0/per_config.csv`).

**v1 (tag `v1-1M-results`).** v1 trained for 1M decisions with a 25-number observation: 5 features per row (distance, searched, claimed, confidence, habit) and no start-room flag (`git show v1-1M-results:trustmap/observation.py`). At the third decision the two searched rooms other than the current one looked identical, although the belief depends on which was the start room (Q15). `results/diagnostics/markov_gap.csv` (5,000 E1 episodes per ρ, 30,000 third-decision states): the two start hypotheses need different rooms in 0.31%, 2.95%, 8.1% and 11.1% of states at ρ = 0.2, 0.4, 0.6, 0.8, with a mean loss of 1.34, 1.69, 2.21 and 2.67 m when wrong; the upper bound on the regret floor this causes is 0.000, 0.0016, 0.029 and 0.070 m. E1 at ρ = 0.4, v1 against now (`results/e1/table.csv` at the tag and at HEAD): PPO-Conf 0.43 ± 0.04 → 0.39 ± 0.01 m, PPO-Binary 0.56 ± 0.04 → 0.53 ± 0.01, PPO-NoPrior 3.00 ± 0.03 → 3.00 ± 0.07. The change mixes two causes (the start-room flag and 1M → 3M decisions).

**Gazebo failures and collisions** (`results/gazebo/launch_*.log`, `runner_*.log`). The robot has no contact sensor, so collisions are not measured; no log line mentions a collision. Nav2's `bt_navigator` reports "Goal failed" exactly 7 times, all in house 200,000, matching the 7 failed goals (PPO-Conf episodes 6, 9, 24; follower 9, 15, 24, 37). Each one follows the same sequence: the controller reports "Failed to make progress" three times (the robot did not move far enough within Nav2's progress window), the recoveries run (costmap clearing, a backup move), then the goal is aborted, i.e. the robot got stuck. "Failed to make progress" appears 147 times in house 200,000 and 17 times in 200,001, mostly recovered by Nav2 on its own. The global planner failed 3 times to plan to (3.65, 3.75) in house 200,000. The bridge process crashed (exit −11) on the last line of `launch_200001.log`, at shutdown after the run.

**Abstract length.** 339 words before Point 11e, 199 after (`pdftotext` of `report/main.pdf` page 1, between "Abstract—" and "Index Terms").

## Log

- 2026-11-17: repository set up; Points 3b, 3c, 4, 5, 6, exact optimum and metrics implemented.
- 2026-11-18: shared geometry; Points 7–8; house generator and pools; Q7–Q9.
- 2026-11-19: Points 9–11, all locked runs (v1, 1M), Gazebo 9e, demo, H4 check, ProcTHOR row, report tables; Q10–Q14 resolved.
- 2026-11-20: critique changes committed and tagged `v1-1M-results`; Q15–Q21 implemented with tests; pilot gives L = 3M; Q22 decided, Q23 provisional; ProcTHOR reconverted at 1.4 m.
- 2026-11-21: 21 runs retrained to 3M; every 2D evaluation, figure and table rerun; demo re-recorded; Gazebo evaluation run (200 episodes, all decisions equal 2D).
- 2026-12-05: Q23 confirmed as A by Khaled; 84 tests pass.
- 2026-12-05: project review against the course guidelines. Found: Python version bug, no learning-curve figure, captions overwritten on regeneration; H2 Binary wording corrected above. Also: Gazebo success gap not significant on a paired test (exact McNemar p = 0.078, 15 vs 6 discordant episodes), report and slides not started.
- 2026-12-05: fixed the three: Python 3.12+ in README and requirements; learning-curve figure of all 21 runs (7d); table captions moved into main.tex (assembled tables checked identical). 87 tests pass.
- 2026-12-05: report sections written (all but Related Work); co-occurrence table generated by `report_tables.py`; report compiles; 87 tests pass.
- 2026-12-06: naming pass (Point 11a/11c). Report: every label (E0–E3, H1–H4, C1–C3) gets a descriptive name where defined (optimum check, main comparison, trust-threshold analysis, calibration study; trust beats both extremes, trust switches at c*, calibration must match, map helps weak habits more), new Table I lists the experiments, and every abbreviation is expanded on first use (PPO, DQN, SPL with formula, A*, σ/logit, ROS 2, Nav2, SDF, DWB, AMCL, ProcTHOR-10K, t-interval, M = million, table column short forms). Locked wording of H1–H4 and C3 unchanged. Float settings changed so the report stays at 9 pages. README: new "Names used in this repository" glossary. Code, results folders and figure titles keep the short labels.
- 2026-12-06: five illustration figures added to the report: `fig_search` (house 200,000 grid and the Q23 GIF episode, PPO-Conf against the follower; PPO-Conf finds the target but has 2.9 m regret, since the optimum checks the kitchen on the way, which the caption says), `variable_hierarchy` (already drawn, now included and committed), `fig_map` (Beta of r per ρ, c against r for κ = 1 and 3), `fig_observation` (the 5 × 6 observation and variant masks), `fig_gazebo` (demo 200,002 episode 1: overhead trail from the video, robot camera). New `trustmap/report_figures.py` (needs ffmpeg for the Gazebo figure). Report now 11 pages; 87 tests pass.
- 2026-12-06: Gazebo pictures added to the report: `fig_demo` (last frame of the 200,002/1 demo video with the decision panel and the driven trail, Results) and a rebuilt `fig_gazebo` (rendered house, labelled robot close-up, robot camera; Experimental Setup). New `trustmap/gazebo_render.py` renders headlessly (Fortress cameras only render while subscribed, so it subscribes with `ign topic -e`). Report still 11 pages.
- 2026-12-06: state-count wording: abstract no longer says "160 states" (now "a small room-level state space"); Method keeps 5·2^5 = 160 as combinations and adds that at most 17 are reachable decision states per episode under the 3-decision cap (1 + 4 + 12; the solver fills 55 table entries). Report recompiled, still 11 pages. The planned backup slide on value iteration should use the same wording.
- 2026-12-06: Introduction shortened (539 → 394 words): map example added, Castelo-Branco details left for Related Work, C1–C3 labels and the label-convention sentence removed (never used later), contributions and closing sentence tightened; meaning of H1–H4 and C3 unchanged. Report still 11 pages.
- 2026-12-06: Introduction contributions 2 and 3 now state the findings (H1 supported, H2 partly, H4 not supported at ρ ≥ 0.4, H3 supported with the Bayes-calibrated comparison) instead of restating the hypotheses; still 11 pages.
- 2026-12-06: Introduction contributions reverted to stating what the paper provides (no findings, which the abstract gives); ProcTHOR/Gazebo sentence folded into contribution 2; still 11 pages.
- 2026-12-06: Background: GAE advantage formula added (sum of TD errors, reducing to G_t − V at γ = λ_GAE = 1).
- 2026-12-06: Table 1 (`tab_cooccurrence`): the text "Habit" column (strong/weak) replaced by the measured "mean max h", the mean over the 5,000 training houses of max_k h_k, computed by `report_tables.mean_max_habit` from `data/houses/train.npz`. Strong: remote 0.66, towel 0.63, alarm clock 0.58, mug 0.53; weak: laptop 0.33, book 0.32, cell phone 0.26, keys 0.25, so the locked 3b groups separate cleanly (gap 0.53 vs 0.33); rows keep the grouping with a rule between the groups. Caption rewritten as Khaled gave it (room-abbreviation key kept). New `tests/test_report_tables.py` (3 tests: DECISIONS worked example, table equals a hand computation on one house of each room spec, grouping and separation on the full pool). The committed PDF is built from the committed sources: there the longer caption pushes Fig. 12 alone onto a 12th page; the working tree with the uncommitted text edits is still 11 pages.
- 2026-12-06: Q24: PPO-Conf trained at κ = 0.5 (5 seeds) and κ = 3 topped up to 5 seeds (28 runs, 87 min each); E3 rerun as 3 × 3 with a κ̂ fit per training κ; κ = 0.5 in fig_map, learning curves (final values moved into the legend) and the report (E3 caption, results, Discussion, Conclusion; abstract left to Khaled). Q25: 1,000 extra test houses and an E1 row. New `trustmap/media.py` and `submission/media/`. Report 12 pages. Note: report/main.tex was overwritten at 22:51:52 by an older copy (probably an open editor buffer) and the edits were reapplied; 87 tests pass.
- 2026-12-06: report/main.tex restored after an editor tab saved an older copy over it: the seven passages committed in 1c7dd64 (κ̂ fits incl. 0.503, E1 extra-rows caption and 1,000-house paragraph, E3 3×3 caption and paragraph, Discussion underconfidence sentences, Conclusion "or underconfidence") put back with references converted to \tabref/\figref; Khaled's uncommitted edits (hyperref, abstract, introduction, GAE, Houses, decision process, habit sentence) kept. Not committed. PDF compiles: 12 pages, no overfull boxes, no undefined references.
- 2026-12-08: SETUP.md added (setup on a new computer for Linux and Windows, quick check, optional Gazebo and report build, common problems, version table of Python packages and system software); Pillow 13.0.0 pinned in requirements.txt (used by demo_video, was installed only as a matplotlib dependency); README Install links to SETUP.md. Checked: pip dry-run of requirements.txt resolves, 90 tests pass, trustmap.evaluate quick check runs in ~13 s. Not committed.
- 2026-12-08: Acknowledgment reworded in report/main.tex and README (Claude used to support software development and to help edit the writing; author verified all output); report recompiled, still 14 pages, no errors. Slide 25 not changed. Not committed.
- 2026-12-08: final submission pass, Phase 1: results CSVs checked identical to HEAD except the dropped SPL (and Gazebo first-decision) columns; SPL removal, results, report and setup committed; ROS pytest plugins blocked in pyproject (91 passed); root clutter removed, .gitignore extended, slide deck committed; seed pairing by seed number (outputs identical); two Python levels documented; Figs. 7, 8, 10, 11 fixed and slide H1 chart with bands added (CSVs unchanged, float pages unchanged); American spelling, measured run time, four references completed, SER-Nav on the slides; pushed to origin (public repository). Facts for the final revision added.
- 2026-12-08: Point 11e applied (R1–R12 and O1–O3; slides unchanged), PDF 14 pages with all checks passed and every new number traced (above); clean-clone check passed (91 tests, evaluate identical, tables byte-identical); submission zip built (79 MB, opens); pushed.
- 2026-12-08: slide deck removed from the repository, `submission/media/` moved to `media/` (`trustmap/media.py` path and README heading), local zip deleted; rebuilding `media/` refreshed three stale copies (E0, E1, H4 figures from Phase 1), all now identical to `results/figures`; 91 tests pass.

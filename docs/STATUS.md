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

**Submission media (2026-12-06; `submission/media/README.md`, built by `python -m trustmap.media`).** 31 files, 5.3 MB: the world, training and result figures, four 2D clips (MP4, GIF, last frame) picked by written rules (E1 four agents on one episode; E2 low against high confidence; E3 overconfident and underconfident maps played by the three training κ), and three Gazebo demo videos with robot-camera stills. Illustrations, not result rows.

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

All eleven points and Q15–Q21 are implemented. Q15: start-room flag, 30 numbers, never masked. Q16: `trustmap/calibration.py` and `BayesCalibrated`. Q17a: `trustmap/pilot.py`, L in `train.py`. Q17b: the E1 final-checkpoint condition. Q18b: Gazebo 50 per house, `gazebo_reference.py`, Wilson intervals, `gazebo/run_evaluation.sh`. Q18c: 1.4 m placement radius. Q20: exploring starts. Q18a/Q21 wording: README and `report/main.tex`. 7d learning curves: `trustmap/learning_curves.py` (figure `learning_curves`, `results/training/learning_curves.csv`). Report tables: `report_tables.py` writes only the table bodies; captions and labels are in `report/main.tex`. Install needs Python 3.12 or newer (README, `requirements.txt`; `pyproject.toml` stays at 3.10 because the Gazebo side imports the package under ROS's Python 3.10). 87 pytest tests pass (`.venv`); the Markov third-decision test now passes as a normal test. Committed: the 21 runs (best/final model, config, validation curve), all 2D results, figures and tables, the Gazebo policy export and 2D reference.

OPEN_QUESTIONS: Q22 (Gazebo episodes 26–50), Q23 (GIF rule), Q24 (κ = 0.5 training, E3 3 × 3, 28 runs; overrides the 9d rejection of Option C) and Q25 (1,000 extra test houses, evaluation only) were decided by Khaled in Claude Code sessions and need to be recorded in DECISIONS by the RL chat.

## Next coding step

Nothing left in the locked plan. Small cleanups found in the 2026-12-05 review, not done (Khaled chose to skip them): seed pairing by position (`[:n]`) in `e1.h4_rows`, `e1.final_checkpoint_rows` and `h4_check` (correct now, silently wrong if a run is missing); `plot_house` writes `houses.png` to the repo root by default; PDFs change on every regeneration because of the embedded CreationDate; stale "1 million decisions" in the `train.py` docstring; unused imports in `metrics.py`, `train.py`, `tests/test_calibration.py`; untracked `houses.png` at the root. `origin/main` is 23 commits behind local `main` (GitHub still has the v1 results) and the tag `v1-1M-results` is not pushed. Report (2026-12-05): `report/main.tex` is written from the results (abstract, introduction, background, methodology, experimental setup, results with captions, discussion, conclusion) and compiles with `latexmk -pdf main.tex` in `report/` (11 pages including references since the five illustration figures were added on 2026-12-06, no overfull boxes; Khaled will shorten the text himself to get back to about 8 pages plus references). Still open: Related Work (at least 10 papers from 2024–2026, from the RL chat's reading list), the Castelo-Branco bibliography entry (title missing) and checking every `refs.bib` field; the E3 figure is left out for space (Table V has the same numbers). Slides not started.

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

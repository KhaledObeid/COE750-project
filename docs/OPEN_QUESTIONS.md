# OPEN QUESTIONS

Written by Claude Code only. Questions the code raised that `docs/DECISIONS.md` does not answer. Khaled brings them to the claude.ai RL Project chat; once decided there, the answer goes into `DECISIONS.md` and the entry here is marked resolved with the date.

Format for each entry: date, file and function affected, the question, the options, Claude Code's recommendation, status (open or resolved on date).

## Open

None. Q22, Q23, Q24 and Q25 were decided by Khaled directly in Claude Code sessions and are listed first under Resolved until DECISIONS.md records them.

## Resolved

### Q25 (2026-12-06): a larger test set of houses (Points 3a, 9b)

- Affects: `trustmap/house.py` `POOL_SEEDS` (new pool `test_extra`), `trustmap/experiments.py` `Condition.pool`, `trustmap/e1.py` `CONDITIONS["extra_houses"]`, `trustmap/report_tables.py` `table_e1_rows`, `report/main.tex`.
- Question (Khaled, 2026-12-06): "could we increase the tests? I don't think 200 is enough to generalize." 3a fixes 200 test houses and 9b 25 episodes per house.
- Finding: the house-to-house 95% range of the E1 numbers (mean of each house's 25 episodes, seed-averaged, 1.97 × sd / √200) is ±0.02–0.03 m for PPO-Conf's regret, and the closest H1 gap (PPO-Binary − PPO-Conf at ρ = 0.4, 0.14 ± 0.03 m) is about four times its range, so 200 houses already pin down the results for this generator; houses from another generator are the ProcTHOR row.
- Options: (A) one extra E1 row on 1,000 more unseen houses (seeds 200,200–201,199, same generator, 25 episodes each, every ρ, main policies and baselines), evaluation only, every other number unchanged, plus one sentence with the house-level ranges; (B) replace the test set with 1,000 houses and rerun every experiment; (C) only the sentence.
- Decided by Khaled in the Claude Code session of 2026-12-06: (A). To be recorded in DECISIONS.md by the RL chat.

### Q24 (2026-12-06): training PPO-Conf at κ = 0.5, E3 as a 3 × 3 (Point 9d, 7d)

- Affects: `trustmap/train_all.py` `GROUPS`, `trustmap/e3.py`, `trustmap/report_tables.py` (E3 table), `report/main.tex`, README.
- Request (Khaled, 2026-12-06): "the full version of training adding κ = 0.5". 9d locked the 2 × 2 and rejected Option C (also training at κ = 0.5), so this overrides a lock and is recorded here.
- Decided by Khaled in this session: PPO-Conf is trained at κ = 0.5 with 5 seeds, and the κ = 3 row is topped up from 3 to 5 seeds (seeds 3 and 4), so every training κ has 5 seeds (9b: seeds added to every variant of a comparison). E3 becomes 3 × 3: policies trained at κ = 0.5, 1 and 3, each tested at κ = 0.5, 1 and 3; Bayes-nominal at every test κ; Bayes-calibrated fitted at each training κ (same Q16 recipe and seed). Training runs: 21 + 7 = 28. H3 and C3 keep their locked wording; κ = 0.5 is reported as an added result next to them. The report and README are updated.
- Also decided: a small set of submission media (a few pictures and videos per major experiment and training, proof of concept rather than every episode), including 2D GIFs of one episode played by the κ = 0.5, 1 and 3 policies.
- Status: decided by Khaled in the Claude Code session of 2026-12-06. To be recorded in DECISIONS.md by the RL chat.

### Q23 (2026-11-20): which episode the two 2D GIFs show

- Affects: `trustmap/demo_select.py` `gif_episode`, `results/demo/demo_2d.gif`, `demo_2d_follower.gif`.
- Question: Q18b asks to re-record both 2D GIFs "by the same selection rule", but the v1 GIF episode (house 200,000, episode 8) was never given a written rule. Replaying the v1 policy shows episode 8 is the first E1 test episode of house 200,000 at rho = 0.4 in which PPO-Conf succeeds, the follower fails, and PPO-Conf's planned distance is shorter (episode 1 also has Conf succeeding and the follower failing, but Conf drove further there).
- Options: (A) write that reconstruction down as the rule and apply it to the retrained policy; (B) keep episode 8 whatever the retrained policy does.
- Recommendation: (A).
- Status: decided provisionally by Claude Code on 2026-11-20 (Khaled asked not to be asked during that session), confirmed by Khaled in the Claude Code session of 2026-12-05: (A). To be recorded in DECISIONS.md by the RL chat.

### Q22 (2026-11-20): where Gazebo episodes 26–50 of each house come from (Q18b, Point 9e)

- Affects: `trustmap/gazebo_runner.py` `gazebo_episodes`, `trustmap/gazebo_summary.py`, new `trustmap/gazebo_reference.py`.
- Question: Q18b asks for 50 Gazebo episodes in each of houses 200,000 and 200,001, but the Gazebo list was "the first N E1 test episodes of the house", and E1 has exactly 25 episodes per house (9b), so episodes 26–50 are not defined.
- Options: (A) episodes 1–25 stay the house's E1 test episodes; 26–50 are drawn by the same recipe for that house with a separate fixed seed (250,000 combined with the house seed); a 2D reference run (PyTorch policy on the saved pool house) of all 100 episodes per policy replaces the E1 records in the episode-by-episode check, and itself is checked against E1 on episodes 1–25; (B) a new dedicated list of 50 per house, checked against a 2D reference run, losing the direct link to the E1 test set.
- Recommendation: (A).
- Status: decided by Khaled in the Claude Code session of 2026-11-20: (A). To be recorded in DECISIONS.md by the RL chat.

### Q15 (2026-11-19): the observation does not show the start room (Point 4a, 8a)

- Affects: `trustmap/observation.py` `build_observation` (4a), the claims in 4a ("the Markov property holds") and 8a ("a policy that sees c can in principle match this optimum").
- Finding (confirmed): a wrong claim puts the object among the three rooms that are neither claimed nor the start room, so the belief depends on the start room. The start room is visible at the first decision (the only searched room) and the second (the searched room that is not the current one), but not at the third, where two searched rooms besides the current one look identical. The memoryless MLP cannot tell them apart. `python -m trustmap.markov_gap` (`results/diagnostics/markov_gap.csv`), over the 5,000 E1 test episodes per rho, all third-decision states with the claimed room unsearched:

  | rho | states where the two start hypotheses need different rooms | mean loss of the wrong one | upper bound on the regret floor this causes (optimum's own path, always guessing wrong) | PPO-Conf regret (E1) |
  |---|---|---|---|---|
  | 0.2 | 0.3% | 1.34 m | 0.000 m | 0.20 m |
  | 0.4 | 3.0% | 1.69 m | 0.002 m | 0.43 m |
  | 0.6 | 8.1% | 2.21 m | 0.029 m | 0.51 m |
  | 0.8 | 11.1% | 2.67 m | 0.070 m | 0.65 m |

  So the gap explains at most about 0.4% of PPO-Conf's regret at rho = 0.4 (the Gazebo rho) and at most about 11% at rho = 0.8. It does not change any H1–H4 conclusion, but the two sentences in 4a and 8a are false as written. `tests/test_markov.py` now checks "same observation, same optimal room" at every decision; the third-decision case is marked as an expected failure (strict), so it starts reporting if the observation is ever fixed.
- Options: (A) add a sixth column, a start-room flag, and retrain everything: 21 runs (about 1.5–2.5 h with 7 in parallel), every evaluation and figure, the 80-episode Gazebo run (2–3 h) and the 10 demo videos, all before 30 November; (B) keep the observation, state the gap in the report as an information limit of the locked observation, give the table above, and correct the 4a and 8a sentences ("the rows contain the current room and searched set but not the start room; at the third decision this hides information the optimum uses; its effect is bounded by …"); (C) B plus the information-limited optimum of 8a Option C as E4.
- Recommendation: (B). The measured effect is far below the seed-to-seed spread at rho ≤ 0.6, and (A) would invalidate the finished Gazebo and demo material for a gain of at most 0.07 m. The start-room flag goes into Future Work.
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): option (A), a sixth feature per row, the start-room flag, seen by all three variants; full retrain.

### Q16 (2026-11-19): a calibrated Bayes baseline for E3 (Point 8d, 9d, C3)

- Affects: `trustmap/baselines.py`, `trustmap/e3.py`, claim C3 (10b).
- Finding: at kappa = 1 Bayes-nominal is the optimum, so PPO approximates something known in closed form. Under miscalibration the honest competitor is not Bayes-nominal but a planner that estimates kappa from the same training data: fit kappa-hat by logistic regression of "claim correct" on logit(c) over training episodes, invert r-hat = σ(logit(c)/kappa-hat), run the same value iteration. It would be near regret 0 in both matching cells and would degrade in the crossed cells exactly like PPO. If so, C3's "a learned policy absorbs miscalibration" is really "fitting from data absorbs it", and a reviewer will ask. E3 already shows Bayes-nominal beating both PPO policies at test kappa = 3 for rho ≤ 0.4.
- Options: (A) add "Bayes-calibrated" as a fifth E3 method (evaluation only, no training; about an hour of code, minutes to run) and reword C3 to "consistent miscalibration can be absorbed from data, by fitting kappa or by PPO, while a shift in calibration breaks both; PPO does it without being told the form of the miscalibration"; (B) no new baseline, but state in the Discussion that a fitted-kappa planner would match PPO in this setting; (C) nothing.
- Recommendation: (A). It costs little and makes C3 defensible. The setting where learning should really beat planning (kappa varying per episode and hidden from the agent, so trust must be inferred from experience) goes into Future Work.
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): option (A), Bayes-calibrated as a fifth E3 method (κ̂ fitted on 20,000 training-like episodes, no-intercept logistic regression on logit(c)); C3 reworded.

### Q17 (2026-11-19): is 1M decisions enough, and how is the checkpoint chosen (Point 7d)

- Affects: `trustmap/train.py` (`TOTAL_DECISIONS`, `ValidationCallback`).
- Finding from the saved validation curves (`runs/*/validation_curve.csv`, regret in m, mean over the 1,000 validation episodes): PPO-Conf flattens from about 600k decisions (all 5 seeds between 0.35 and 0.44 for the last 8 checks, noise about ±0.03), and PPO-Binary from about 700k (0.95–1.07). PPO-NoPrior, which the critique did not look at, is still falling at 1M in every seed (about 3.9 m at 100k to 3.5–3.7 m at 1M). An under-trained NoPrior inflates the NoPrior − Conf gap behind H1 and H4.
- Checkpoint selection: the critique suggests selecting on validation return instead of validation regret, because regret uses the true r and is "noisier". Claude Code disagrees on the second point: expected regret removes the luck of where the object was, so it is the lower-noise criterion, and return would make picking a lucky checkpoint more likely, not less. Using r on validation houses is not test leakage (separate seed range); it is a simulator-only advantage that the report can state.
- Options: (A) one diagnostic run each of PPO-Conf and PPO-NoPrior, seed 0, at 3M decisions (about 30 min each alone; `python -m trustmap.train --variant noprior --seed 0 --total-decisions 3000000 --out runs_long`), reported in the Discussion as "longer training", with no change to the main results unless the gap moves a lot; (B) retrain all 15 main runs at 3M (all results, Gazebo and demo would be redone); (C) nothing, state it as a limitation. For the checkpoint: (1) keep regret selection and add one robustness line (E1 at rho = 0.4 with `final_model.zip` instead of `best_model.zip`; minutes, no training); (2) switch to return.
- Recommendation: (A) and (1). If the 3M NoPrior run ends well below 3.5 m, bring that number back to the RL chat before deciding on (B).
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): Q17a all 21 runs retrained at one length L ∈ {2M, 3M, 5M} chosen by a PPO-NoPrior pilot; Q17b regret selection kept, plus an E1 row at ρ = 0.4 with each run's final checkpoint.

### Q18 (2026-11-19): what the Gazebo rows show, and their intervals (Point 9e)

- Affects: `trustmap/gazebo_summary.py`, `trustmap/report_tables.py`, README, report text.
- Finding (confirmed): by the "Cost of a decision" lock, the Gazebo decision row is computed on planned distances with the shared RoomSearch rules, so it re-plays the 2D trust result; the old `same_as_2d` column compared the runner with a re-play of the same exported policy and was true by construction. Done this session (implements 9e's "must equal the 2D results on the same episodes", no locked choice changed): the summary now reports `matches_e1`, an episode-by-episode comparison of Gazebo success, SPL, regret and planned distance with the stored E1 records (PyTorch policy on the saved pool house). All 80 episodes match, which checks the numpy export, the house rebuilt from its seed and the episode list. The README now says plainly that Gazebo adds the end-to-end row, not a new trust measurement. The runner, exporter and demo now assert that a rebuilt house equals the saved pool house.
- Still to decide: (1) report Wilson 95% intervals for the 40-episode success rates (PPO-Conf 0.95 [0.83, 0.99], follower 0.70 [0.55, 0.82]; end-to-end 0.90 [0.77, 0.96] and 0.65 [0.50, 0.78]); (2) the "transfer" wording in the report and slides: call it "the same decisions executed by a real navigation stack", not policy transfer, since closing the loop (camera at the real pose decides found or not) would change the locked design; (3) the 1.5 m placement edge case: the lock "Gazebo results kept as measured" forbids changing object placement, so the code is unchanged and now documents the case in `generator.object_candidates`.
- Recommendation: (1) yes; (2) yes; (3) keep as is, one sentence in the limitations.
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): Q18a wording "the same decisions executed by a real navigation stack"; Q18b 50 episodes per house (100 per policy) with raw counts and Wilson 95% intervals; Q18c object placement radius 1.4 m (camera range stays 1.5 m), "Gazebo results kept as measured" retired.

### Q19 (2026-11-19): statistics in the report (Points 9b, 10a, Q12.4)

- Affects: `trustmap/e1.py`, `trustmap/h4_check.py`, `trustmap/experiments.py` `t_interval`, report text.
- Findings: (1) H4 pairs NoPrior seed k with Conf seed k (Q12.4). The critique calls this invalid; it is not: the per-seed differences are independent and identically distributed whatever the pairing, so the paired t-interval is valid, and here seed k of both variants shares its training episode stream, so the results are correlated (r = 0.58 strong, 0.43 weak at rho = 0.4) and pairing is reasonable. Welch's interval gives almost the same answer (strong gap 2.74 ± 0.066 paired against ± 0.083 Welch; weak 2.40 ± 0.054 against ± 0.058). (2) Baselines carry no interval; a bootstrap over the 200 test houses gives about ±0.1 m (follower 2.01 [1.91, 2.11], nearest 3.84 [3.65, 4.04] at rho = 0.4). No H1 conclusion changes. (3) The t-table is exact for the degrees of freedom used (2 and 4); scipy would only add a dependency. (4) The many 95% intervals are not a corrected family of tests.
- Options: (a) keep the paired H4 interval and add one sentence on why it is valid, or switch to Welch; (b) add house-bootstrap intervals to the baseline rows of the E1 table (no new runs); (c) state in the report that intervals are descriptive, not a corrected family of tests.
- Recommendation: (a) keep paired, with the sentence; (b) yes; (c) yes.
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): (a) paired H4 interval kept, with one sentence; (b) no baseline intervals, table note instead; (c) one sentence that the intervals are descriptive.

### Q20 (2026-11-19): E0 does not fully converge (Point 8c)

- Affects: `trustmap/qlearning.py` `q_learning`, `trustmap/e0.py`.
- Finding (confirmed): after 50,000 episodes, agreement with the optimum is 0.95 on the first room but 0.82 over all decision states, and max |Q − Q*| stays about 1.6 house-widths, because some state-action pairs are reachable only through ε and are never or rarely updated. 8c says E0 "must converge to the value-iteration Q-values and pick the same rooms", so the current implementation (ε = 0.2 from the start state, a Claude Code choice) does not meet the lock.
- Prototype (scratch only, not committed, same 20 configurations and step size): with exploring starts (each training episode starts in a uniformly drawn decision state with a uniformly drawn first action, Sutton and Barto Ch. 5, M4-1), max |Q − Q*| is 0.04 house-widths on average (worst 0.06), agreement over all decision states 0.987, and 0.994 when choices within 0.01 house-widths of the best count as agreeing. Without exploring starts, at the same 50,000 episodes: 1.64, 0.82, 0.83.
- Options: (A) exploring starts as in the prototype; report max |Q − Q*| and agreement with a 0.01 tie tolerance; rerun E0 (about a minute); (B) decaying ε from the start state only; (C) keep E0 and report only the start-state numbers.
- Recommendation: (A); it is course material and makes "tabular RL reaches the optimum" true for every state.
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): option (A), exploring starts; E0 reports max |Q − Q*|, agreement over all decision states (strict and 0.01 tie tolerance) and first-room agreement.

### Q21 (2026-11-19): world design claims and how H4 is presented (Points 3a, 3b, 10a)

- Affects: report text; optionally a small analysis script.
- Findings: (1) all houses come from one generator family (two zones of parallel strips, door tree), and the policy sees a house only through its 5 × 5 distances, so "5,000 houses guard against memorization" overstates the variety; the ProcTHOR row is the stronger evidence. (2) The co-occurrence table is hand-written ("a draft" in 3b). (3) The critique suggests presenting the post hoc H4 split as the main H4 result. Claude Code disagrees: H4 was stated before the results, so the overall test must stay the main H4 result, reported as mostly not supported, with the split as the labelled post hoc explanation (as DECISIONS already says). Promoting a split chosen after seeing the result would be the questionable move.
- Options: (a) a short diversity analysis of the normalized distance profiles (our pool against ProcTHOR; evaluation only, about an hour) and text that leans on the ProcTHOR row; (b) compare the hand-written table with object frequencies in ProcTHOR's placements as a sanity check, without changing the world (changing the table would mean retraining everything); (c) wording only: one limitation sentence each.
- Recommendation: (c) for both, plus (a) if time remains; keep H4's presentation as locked.
- Status: resolved 2026-11-20 (DECISIONS.md, answers to Q15–Q21): (a) and (b) wording only (limitation sentences); (c) overall H4 test stays the main result, the split stays labelled post hoc.

### Q13 (2026-11-19): H4 check, ties for "the target's most likely room by habit"

- Affects: `trustmap/h4_check.py` `claim_on_habit_room`.
- Question: a house can have two rooms with the same highest habit weight (for example two bedrooms for a bedroom target). Does a claim on either of them count as "the claimed room was the most likely room by habit"? The start room (already searched) is also included when taking the maximum, as written ("in that house").
- Options: (a) any tied room counts; (b) only the lowest-index tied room counts; (c) exclude episodes with a tie.
- Decided provisionally by Claude Code: (a), the simplest reading.
- Status: resolved 2026-11-19 (DECISIONS.md, answers to Q13-Q14): (a) as implemented; the report notes that weak-habit targets have many ties (keys: four rooms at weight 3).

### Q14 (2026-11-19): ProcTHOR-10K converter details the DECISIONS paragraph does not fix

- Affects: `trustmap/procthor.py` (`convert`, `convert_all`).
- Choices: (1) room centre for the viewpoint rule = centroid of the room's floor cells, since ProcTHOR rooms can be L-shaped (our generator uses the rectangle centre, which is the same thing for a rectangle); (2) a door's `holePolygon` offsets are measured along the wall from the wall polygon's first point (ProcTHOR's p0); the other reading would only mirror a door along its own wall, not change which rooms connect; (3) walls marked `empty` draw no wall (open kitchen-living connections); the entrance door to the outside stays closed; (4) the dataset is `prior.load_dataset("procthor-10k")` at its default (latest) revision with `prior` 1.0.3; (5) converted houses get ids 1,000,000 + index (test split) and 1,100,000 + index (validation split); (6) the evaluation also plays the optimum as the regret-0 reference line, as in E1.
- Result: the test split has 99 five-room houses, all valid; 1 validation house completes the 100. No house was skipped.
- Status: resolved 2026-11-19 (DECISIONS.md, answers to Q13-Q14): accepted as implemented; the dataset revision id is written to results/procthor/. A conversion check on all 100 houses is required before the row is reported (`trustmap/procthor_check.py`).

### Q10 (2026-11-19): what the lambda sensitivity row and the uniform ablation row train

- Affects: `trustmap/train_all.py` (`GROUPS`), `trustmap/e1.py` (`CONDITIONS`, `methods_for`).
- Question: 7d lists "3 seeds for each extra row (PPO-Conf at kappa = 3, the uniform-placement ablation, the lambda sensitivity row), about 21 runs". 15 + 3 + 3 + 3 is 24, while 15 + 3 + 3 is exactly 21, which suggests the lambda row trains nothing. Two things are unclear. (a) The lambda row (3c: "an E1 sensitivity row varying lambda, for example 0, 0.5, 1"): either PPO-Conf is trained at another lambda (which one, or both 0 and 1, i.e. 3 or 6 runs), or the main policies trained at lambda = 0.5 are only tested at lambda = 0 and 1 (no training; this tests robustness to a changed error model rather than the conclusion in a different world). (b) The uniform ablation (3b): only PPO-Conf trained and tested with `placement = uniform` (3 runs), or also PPO-NoPrior so that the Conf minus NoPrior gap can be shown without commonsense.
- Implemented now (placeholders): `train_all` trains the uniform row as PPO-Conf only (3 seeds) and has no lambda group; `python -m trustmap.e1 --condition lam0 lam1` tests the main policies at lambda 0 and 1 (evaluation only), and is not run by default.
- Recommendation: (a) evaluation-only at lambda 0 and 1 for every main variant, which matches "about 21 runs" and needs no training; (b) PPO-Conf only, as implemented.
- Status: resolved 2026-11-19 (DECISIONS.md, answers to Q10-Q12): (a) the lambda row is evaluation-only, the main policies of every variant tested at lambda 0 and 1; (b) the uniform row trains PPO-Conf only (3 seeds). 21 runs in total. Code already matched; comments updated.

### Q11 (2026-11-19): Gazebo choices the 9e lock does not cover

- Affects: `trustmap/gazebo_export.py`, `gazebo/launch/house.launch.py`, `gazebo/config/nav2_params.yaml`, `trustmap/gazebo_runner.py`.
- Choices made, all working in a headless test (2 episodes in house 200,000: Nav2 reached every goal, the virtual camera agreed with the search rules, decisions identical to 2D, driven distance within 4% of planned):
  1. Localization: the robot pose comes from Gazebo's OdometryPublisher (ground truth); no AMCL. Nav2 still plans on the map and avoids obstacles with the lidar. Reason: each episode moves the robot to a new start room, which wheel odometry cannot follow, and AMCL would add a localization error that is not part of the trust question. The end-to-end row therefore measures driving (planning and control), not localization.
  2. Which two test houses: test seeds 200,000 and 200,001 (the first two of the test pool), unless Khaled prefers to pick two by eye.
  3. Nav2 settings: nav2_bringup's Humble defaults with robot radius 0.20 m, global costmap at 0.10 m, inflation radius 0.45 m, goal tolerance 0.10 m, max speed 0.30 m/s; per-goal timeout 120 s. Walls are 1.0 m high.
  4. When Nav2 fails a goal twice, the robot is moved to the viewpoint so the decision episode can finish; the failure counts only in the end-to-end row ("Cost of a decision").
  5. End-to-end success = decision success, no navigation failure, and the virtual camera saw the target at the robot's true pose.
- Recommendation: accept 1-5.
- Status: resolved 2026-11-19 (DECISIONS.md, answers to Q10-Q12): 1-5 accepted as implemented (ground-truth pose, no AMCL; houses 200,000 and 200,001; the listed Nav2 settings and 120 s goal timeout; move to the viewpoint after two failed attempts; end-to-end success definition).

### Q12 (2026-11-19): small analysis choices in E1 and E2

- Affects: `trustmap/e1.py`, `trustmap/e2.py`, `trustmap/optimum.py` `confidence_threshold`.
- Choices made: (1) E2 pools the E1 test episodes of all five rho values (25,000 at kappa = 1); (2) bins of c - c* are 0.05 wide over [-1, 1], and bins with fewer than 30 episodes are not drawn; (3) panel (b) splits PPO-Conf's episodes at the median scaled distance from the start room to the claimed room (near / far) to show the jump does not depend on distance; (4) H4 pairs PPO-NoPrior seed k with PPO-Conf seed k and gives a t-interval over the 5 paired differences; (5) episodes where the claim only ties at r = 1 (a room lies exactly on a shortest path to the claimed room, so searching it first is free) count as "no c*", like episodes where the optimum never switches; (6) at rho = 0, ties between the claimed room and such an on-the-way room are broken by room index in value iteration, so the optimum's and Bayes-nominal's first-decision success at rho = 0 can be slightly below 1 with zero regret.
- Recommendation: accept 1-6.
- Status: resolved 2026-11-19 (DECISIONS.md, answers to Q10-Q12): 1-6 accepted as implemented.

### Q7 (2026-11-18): training and evaluation settings the code needs before real runs (Point 9)

- Affects: `trustmap/train.py` (`TRAIN_RHO_RANGE`, `VALIDATION_EPISODES`, `VALIDATION_SEED`), `trustmap/ppo.py` `PPOPolicy` (`deterministic`), `trustmap/evaluate.py` and `trustmap/evaluation.py` `make_episodes`.
- Question: Points 7 and 8 are locked, but running them needs five settings DECISIONS.md does not give yet. Each is implemented as a clearly marked placeholder and written into every run's `config.json`.
  1. Training mix of ρ. The proposal says "trained with ρ uniform in [0, 0.8]". Placeholder: ρ drawn uniformly from [0, 0.8] at every reset, so one run sees all corruption levels.
  2. Validation set (7d checkpoint selection). Placeholder: 1,000 fixed episodes from the validation houses, ρ drawn per episode from the training range, same κ, λ and placement as the run, seed 100,000.
  3. Greedy or sampled actions at evaluation. Placeholder: greedy (the highest-probability room). Sampling would add noise to every metric; greedy is the usual choice for reporting a trained policy.
  4. Test episodes. Placeholder: for each ρ, 200 episodes, house drawn uniformly from the 200 test houses, seed 200,000 for every method and every ρ (paired evaluation).
  5. When validation runs inside a rollout. SB3 collects 16,384 decisions per update (2,048 × 8 copies), so the "every 50,000 decisions" check lands partway through a rollout and evaluates the policy from the last update. A 1M run actually ends at 1,015,808 decisions (62 whole rollouts).
  6. Bayes-nominal edge case (`trustmap/baselines.py`). If the displayed c rounds to exactly 1 while the claim is wrong, the nominal belief leaves no probability for any other room. Placeholder: fall back to the nearest unsearched room. This needs r within about 10⁻⁶ of 1 with κ > 1, so it should essentially never happen.
- Recommendation: accept 1–6 as written; they follow the proposal and the 7d text.
- Status: resolved 2026-11-18 (DECISIONS.md, answers to Q7-Q9, 9a, 9b): all as implemented, except the test set, now 5,000 episodes per rho, exactly 25 per test house (`evaluation.make_test_episodes`).

### Q8 (2026-11-18): "success within 1 decision" penalizes optimal on-the-way searches (Point 6b/9, observation)

- Affects: how E2 reads `success_first_decision` in `trustmap/metrics.py`; no code change needed.
- Observation: on 400 stand-in test episodes at ρ = 0.2 (mean r 0.8), the exact optimum's first search was not the claimed room in 147 of them (37%). In those cases the room searched first lies almost exactly on the way to the claimed room (median detour 2%) and holds the object with a probability around 6%: searching it first costs almost nothing, so the optimum does it, then continues to the claim. As a result, the optimum's first-decision success (0.56) was lower than the blind greedy follower's (0.82). Rechecked on the generated test houses (A* distances): at ρ = 0.2 the optimum skips the claimed room first in 99 of 400 episodes (25%), at ρ = 0.4 in 178 of 400 (45%), with a median detour of about 10%, so the effect is real in the actual houses too, though smaller than in the stand-ins. 6b calls "success within 1 decision" the clearest sign of correct trust, but by itself it would rate the optimal policy as trusting the map too little.
- Options: (a) keep it as a secondary metric and always show it next to the optimum's own value; (b) replace it in E2 with "agreement with the optimum's first room" (already in the proposal's E2) or "the claimed room was searched before any room off the way"; (c) drop it.
- Recommendation: (a) together with (b): report it only alongside the optimum's value, and use agreement with the optimum's first choice as the trust measure in E2.
- Status: resolved 2026-11-18: first-decision success stays a secondary metric shown next to the optimum's own value; the trust measure is the 9c follow rate against c - c* (E2).

### Q9 (2026-11-18): small generator choices not spelled out in the engineering parameters

- Affects: `trustmap/generator.py` (`_draw_geometry`, `_place_doors`, `_neighbours`, `generate_house`, `object_candidates`).
- Question: implementing the locked generator needed these choices. All of them follow Khaled's "simplest option that works" rule, and none touches the trust question. Please confirm or change them.
  1. The public zone always takes the low-coordinate side of the first cut. A mirrored house has identical distances, so this changes nothing.
  2. The order of rooms inside each zone is shuffled per house (otherwise, for example, the kitchen would always sit at the same end of the public zone).
  3. A private room that touches several public rooms gets its one door to a random one of them; the same for a private room choosing among several connected private rooms.
  4. Two rooms count as neighbours (a door is possible) only when their shared wall is at least 1.2 m long, so the centred 1.0 m door stays clear of the 0.1 m half-walls at each end.
  5. On rejection only the geometry is redrawn, not the room types, so the fifth-room shares stay exactly 50/25/25 (redrawing the types too would make the rarely-valid specs rarer). The training pool came out bedroom 2,508, office 1,276, dining 1,216.
  6. Room borders, cuts and door centres are rounded to the 0.10 m grid, so every wall is exactly two cells thick and every door exactly ten cells wide.
  7. The 2D grid has no furniture yet. The engineering parameters do not mention furniture in the grid; the Gazebo world has simple box furniture (Point 2). If furniture goes into the Gazebo world, it should also go into the shared grid so that A* and the camera agree in both simulators.
  8. Object placement also requires the object to be at least the robot radius (0.2 m) from the viewpoint (not under the robot) and not visible from any other room's viewpoint. The second part is what makes "impossible elsewhere" true; without it, an object near a door could be seen from a small neighbouring room.
- Recommendation: accept 1–6 and 8 as written; for 7, keep the 2D grid without furniture and put no furniture where it would block a viewpoint or a path.
- Status: resolved 2026-11-18: 1-6 and 8 accepted; 7: no furniture in either simulator, rooms told apart by floor colour, target as a visual-only model in Gazebo.

### Q2 (2026-11-17): house generator parameters (Point 3a)

- Affects: the house generator (not yet written), so nothing generated by it exists yet.
- Question: 3a fixes the method (ProcTHOR-style room-spec tree, public zone kitchen + living (+ dining), private zone bedroom(s) + bathroom (+ office), growth weights, 1.0 m doors, bathroom one door, open connection only kitchen–living, entrance in kitchen or living, rejection sampling). These numbers and rules are still needed:
  1. Footprint size range (width and depth in meters), probability of one or two corner cuts, and cut size.
  2. Growth weight of each room type, the split order (zones first, then rooms), how the split direction is chosen, and a minimum room width.
  3. Door graph: which room pairs must or may be connected by doors, apart from the bathroom and kitchen–living rules (for example, must every private room open onto the living room?). Which adjacency rules make a house rejected.
  4. Where a door sits on a shared wall (centered or random).
  5. What the entrance is used for, since the start room is drawn by the 3c recipe, not at the entrance.
- Recommendation: decide these in one message in the RL chat, using ProcTHOR's defaults where they exist. I can draft a full parameter proposal if that helps.
- Status: resolved 2026-11-18 (DECISIONS.md, engineering parameters). Implemented in `trustmap/generator.py`; the small choices it still needed are in Q9.

### Q3 (2026-11-17): occupancy grid, A* and viewpoints

- Affects: the occupancy grid and planned-distance table inside the generator, and the shared A* used by both simulators.
- Question: grid cell size and wall thickness; whether A* moves in 4 or 8 directions (8 directions with diagonal cost √2 gives shorter, more realistic lengths); whether walls are inflated by the robot radius before planning, and by how much; where each room's viewpoint is (for example the free cell nearest the room center).
- Recommendation: 0.05 m cells, 8-connected A*, inflate by the robot radius used in Gazebo, viewpoint at the free cell nearest the room center.
- Update 2026-11-18: `trustmap/grid.py` and `trustmap/planning.py` now exist with cell size, connectivity and inflation radius as required arguments (no defaults), so answering Q3 only fills in numbers. Two small rules were implemented provisionally and can be flipped if the RL chat disagrees: (i) 8-connected moves may not cut a wall corner (a diagonal step needs both side cells free); (ii) inflation blocks every cell whose center is within the radius of a blocked cell's center. Speed, pure Python: one 5×5 distance table for a 12 m × 10 m house takes about 1.8 s at 0.05 m cells and 0.4 s at 0.10 m cells, so precomputing the ~5,400 pool houses once takes about 2.8 h or 40 min. Either is acceptable since it runs once and is saved; 0.10 m is worth considering if Nav2's map resolution allows it.
- Status: resolved 2026-11-18 (0.10 m cells, 0.20 m walls, 8-connected A*, 0.20 m inflation, viewpoint at the free cell nearest the room centre). Implemented in `trustmap/generator.py` with `grid.py` and `planning.py`. Pool build measured: 5,000 training houses in 9.3 min on 8 cores.

### Q4 (2026-11-17): virtual camera and object position inside a room

- Affects: the shared virtual camera (field-of-view cone plus line-of-sight ray casting).
- Question: the camera's field-of-view angle; the robot's heading on arrival at a viewpoint (fixed, facing the room center, or a 360° turn); where the target object sits inside its room. This matters because the exact optimum assumes that searching the object's room always finds it ("detection is deterministic"), so the object must always be visible from the viewpoint within about 1.5 m.
- Options: (a) a 360° look at the viewpoint and the object placed within 1.5 m with clear line of sight; (b) a fixed field of view and the object placed inside the view cone.
- Recommendation: (a), because it guarantees detection in the object's room and keeps the optimum exact.
- Update 2026-11-18: `trustmap/camera.py` now exists: view cone, range (1.5 m from the Agreements) and line-of-sight ray cast; the field-of-view angle is a required argument (2π = 360° look). Two rules were implemented provisionally: (i) the target's own cell is not checked for walls, so an object standing on furniture (a blocked cell) can still be seen if nothing else is in the way; (ii) a ray passing exactly through a cell corner checks both cells beside the corner. Still needed: the angle, the heading on arrival, and the object placement rule.
- Status: resolved 2026-11-18 (detection within 1.5 m with line of sight, 360° look, object on a random valid cell of its room). Implemented in `trustmap/generator.py` `object_candidates` / `place_object`.

### Q5 (2026-11-17): the single development house

- Affects: development setup before the pool is used (3a: "development starts in one fixed house").
- Question: should it be generator seed 0, or a hand-made house?
- Recommendation: generator seed 0, so it uses the same code path as the pool.
- Status: resolved 2026-11-18 (generator seed 0, checked by eye with `python -m trustmap.plot_house 0`).

### Q6 (2026-11-17): exact definition of decision regret

- Affects: `trustmap/metrics.py` (regret not yet written), using `trustmap/optimum.py`.
- Question: 6b lists decision regret as a metric but does not define it. Two choices are needed. (a) Expected or realized: regret = V*(start) − V^π(start), both computed exactly from the episode's belief (the policy's expected return is found by evaluating its choices over the same 160 states), or regret = V*(start) − the return the policy actually got in that episode (noisy, since luck decides where the object was). (b) Which probability the reference optimum uses for "claim correct": the true r (the optimum of the real generator; with κ known per condition, c maps one-to-one to r, so this is the best any policy seeing c can do) or the displayed c.
- Recommendation: (a) expected regret, computed exactly, reported in meters by multiplying by the house's largest distance; (b) the true r. `solve_episode` already defaults to r and accepts any other value.
- Status: resolved 2026-11-17 in DECISIONS.md 8a/8b (expected decision regret per decision, summed, in meters; optimum with the true r). Implemented 2026-11-18 in `trustmap/metrics.py` `decision_regret`.

### Q1 (2026-11-17): scope of `placement = uniform`

- Affects: `trustmap/cooccurrence.py` `room_weights`, used by `trustmap/episode.py` `generate_episode`.
- Question: 3b says "uniform is just the table with every weight set to 1", but the table is used in three places: the wrong-claim object draw, the table branch of the λ claim draw, and the habit feature (4a). Which of these become all-ones?
- Options: all three; placement only; placement plus habit.
- Recommendation: all three, so the ablation world has no commonsense at all.
- Status: resolved 2026-11-17 (all three; recorded in DECISIONS.md 3b).


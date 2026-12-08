# Gazebo evaluation results

Run on 2026-11-21 with `gazebo/run_evaluation.sh` (houses 200,000 and 200,001, ρ = 0.4, 50 episodes per house per policy).

- `house_<seed>.csv`: raw per-episode rows written by `trustmap.gazebo_runner`, one per episode and policy (decision metrics on planned distance, driven distance, overhead, Nav2 failures, camera check).
- `reference_2d.csv`: the same episodes played in the 2D simulator by `trustmap.gazebo_reference`; every Gazebo decision is checked against it.
- `summary.csv`: the two reported rows per policy (decision and end-to-end), built by `trustmap.gazebo_summary`; this is what the report's Gazebo table uses.
- `launch_<seed>.log`, `runner_<seed>.log`: logs of Gazebo, the bridge, Nav2 and the runner.

Note: the `spl` column in `house_*.csv` and `reference_2d.csv` (and `success_first_decision` in `house_*.csv`) is unused since 2026-12-07, when SPL was dropped from the metrics; the raw files were not rerun or edited, and `summary.csv` no longer contains these columns.

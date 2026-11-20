#!/usr/bin/env bash
# The whole Gazebo evaluation (Point 9e, Q18b) in one command, unattended (about 4-5 hours; the 2026-11-19 run took about 50 min per 40 episodes):
#
#   gazebo/run_evaluation.sh
#
# 1. checks that the exported PPO-Conf policy, the 2D reference and the worlds exist
#    (prepared beforehand with the training environment, see the README);
# 2. runs 50 episodes in each of houses 200,000 and 200,001 at rho = 0.4 for PPO-Conf
#    (median-validation seed) and the greedy map follower: 200 episodes in total;
# 3. writes results/gazebo/summary.csv (raw counts and Wilson 95% intervals) and the
#    report tables.
#
# Old per-house files in results/gazebo/ are moved to results/gazebo/previous/ first.
# Logs: results/gazebo/launch_<house>.log and runner_<house>.log.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
OUT=results/gazebo
VENV_PY="$REPO/.venv/bin/python"

for f in gazebo/policies/ppo_conf.npz "$OUT/reference_2d.csv" \
         gazebo/worlds/house_200000/world.sdf gazebo/worlds/house_200001/world.sdf; do
    if [ ! -e "$f" ]; then
        echo "missing $f: run the preparation commands in the README (Gazebo test) first"; exit 1
    fi
done

mkdir -p "$OUT/previous"
for f in "$OUT"/house_*.csv "$OUT"/launch_*.log "$OUT"/runner_*.log; do
    [ -e "$f" ] && mv "$f" "$OUT/previous/"
done

start=$(date +%s)
for house in 200000 200001; do
    echo "$(date '+%H:%M') house $house: 50 episodes x 2 policies"
    gazebo/run_house.sh "$house" "$OUT" -- --episodes 50 \
        --policy gazebo/policies/ppo_conf.npz --policy follower
done
echo "Gazebo runs done in $(( ($(date +%s) - start) / 60 )) min"

"$VENV_PY" -m trustmap.gazebo_summary
"$VENV_PY" -m trustmap.report_tables
echo "done: $OUT/summary.csv and report/tables/tab_gazebo.tex"

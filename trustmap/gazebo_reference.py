"""2D reference for the Gazebo decision row (Q18a, Q22).

    python -m trustmap.gazebo_reference      # in the training environment (needs PyTorch)

The Gazebo decision row is a re-play of the 2D decisions by design ("Cost of a
decision"), so its episode-by-episode agreement with the 2D simulator is a
code-consistency check: Gazebo uses the numpy export of the policy on a house
rebuilt from its seed under ROS's Python, while this reference uses the
PyTorch network on the saved pool house, in the training environment.

For every Gazebo episode (50 per house, gazebo_runner.gazebo_episodes) and
both Gazebo policies (the exported PPO-Conf run and the greedy follower), the
episode is played in 2D and its success, SPL, regret and planned distance are
written to results/gazebo/reference_2d.csv. Episodes 1-25 of each house are
E1 test episodes, so for them the reference is also checked against the
stored E1 records (results/e1/main_rho0.4.npz); a mismatch stops the script.
gazebo_summary.py then compares every Gazebo episode with this file.
"""

import csv
from pathlib import Path

import numpy as np

from trustmap.baselines import GreedyMapFollower
from trustmap.episode import DEFAULT_MAX_DECISIONS
from trustmap.evaluation import play
from trustmap.gazebo_runner import E1_PER_HOUSE, EPISODES_PER_HOUSE, gazebo_episodes
from trustmap.metrics import episode_metrics
from trustmap.optimum import solve_episode
from trustmap.pool import load_pool

REPO = Path(__file__).resolve().parent.parent
HOUSES = (200_000, 200_001)                     # 9e, Q11.2
GAZEBO_POLICY = REPO / "gazebo" / "policies" / "ppo_conf.npz"
E1_RECORDS = REPO / "results" / "e1" / "main_rho0.4.npz"
OUT = REPO / "results" / "gazebo" / "reference_2d.csv"
FIRST_TEST_HOUSE = 200_000
FIELDS = ("success", "spl", "regret_m", "distance_m")


def ppo_policy():
    """PyTorch PPO-Conf of the run exported to Gazebo, and its E1 record key."""
    import torch
    from sb3_contrib import MaskablePPO

    from trustmap.observation import Variant
    from trustmap.ppo import PPOPolicy

    torch.set_num_threads(1)
    source = Path(str(np.load(GAZEBO_POLICY, allow_pickle=True)["source"]))  # .../conf_..._seed2/best_model.zip
    seed = source.parent.name.split("_seed")[-1]
    return PPOPolicy(MaskablePPO.load(source, device="cpu"), Variant.CONF), f"ppo_conf/{seed}"


def main():
    houses = {h.seed: h for h in load_pool("test")}
    records = np.load(E1_RECORDS)
    ppo, ppo_key = ppo_policy()
    policies = (("ppo_conf", ppo, ppo_key), ("Greedy map follower", GreedyMapFollower(), "follower/None"))
    rows, checked = [], 0
    for name, policy, key in policies:
        for house_seed in HOUSES:
            house = houses[house_seed]
            for i, ep in enumerate(gazebo_episodes(house_seed, EPISODES_PER_HOUSE)):
                # Same rng as the Gazebo runner (only the Random baseline would use it).
                search = play(policy, house, ep, DEFAULT_MAX_DECISIONS, np.random.default_rng([house_seed, i]))
                m = episode_metrics(search, solve_episode(house, ep, DEFAULT_MAX_DECISIONS))
                row = {"policy": name, "house": house_seed, "episode": i, "success": int(m.success),
                       "spl": round(m.spl, 6), "regret_m": round(m.regret_m, 6), "distance_m": round(m.distance_m, 6)}
                rows.append(row)
                if i < E1_PER_HOUSE:  # an E1 test episode: must equal the stored E1 record
                    j = (house_seed - FIRST_TEST_HOUSE) * E1_PER_HOUSE + i
                    assert records["episode/house_seed"][j] == house_seed
                    for f in FIELDS:
                        if abs(row[f] - float(records[f"{key}/{f}"][j])) > 1e-6:
                            raise SystemExit(f"{name} house {house_seed} episode {i}: {f} differs from E1")
                    checked += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} episodes; {checked} E1 episodes match the E1 records)")


if __name__ == "__main__":
    main()

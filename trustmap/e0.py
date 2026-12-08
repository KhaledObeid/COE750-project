"""E0: tabular Q-learning reaches the exact optimum (Point 8c).

    python -m trustmap.e0
    python -m trustmap.e0 --figures-only

For a fixed set of episode configurations (house, target, claim, r, start
room), drawn from the test houses at rho 0.2, 0.4, 0.6 and 0.8 (5 each), tabular
Q-learning (M4-2) with exploring starts (Q20, see qlearning.py) is trained on
the room-level table, state = (current room, searched set), and compared
during training with the value-iteration Q-values. Recorded after
500 ... 50,000 training episodes, over all reachable decision states:

  max_q_error          largest |Q(s, a) - Q*(s, a)| over every state and
                       allowed room, in house-widths
  state_agreement      share of decision states where the greedy room equals
                       the optimum's room (strict)
  state_agreement_tol  the same, counting a greedy room as agreeing when its
                       Q* is within 0.01 house-widths of the best (near-ties)
  first_agreement      the greedy first room equals the optimum's first room

This links the project to the course: when the state is a small table,
tabular RL reaches the optimum; what PPO adds is generalization across houses
and confidence values. Outputs: results/e0/curve.csv, results/figures/e0_qlearning.
"""

import argparse
import multiprocessing

import numpy as np

from trustmap.episode import DEFAULT_MAX_DECISIONS, EpisodeConfig
from trustmap.evaluation import make_test_episodes
from trustmap.experiments import RESULTS_DIR, TEST_SEED, save_figure, t_interval, write_csv
from trustmap.optimum import object_belief, solve_episode
from trustmap.pool import load_pool
from trustmap.qlearning import q_learning, reachable_decision_states

RHOS = (0.2, 0.4, 0.6, 0.8)
CONFIGS_PER_RHO = 5
CHECKPOINTS = (500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000)


TIE_TOLERANCE = 0.01  # house-widths (Q20)


def run_config(job):
    index, house, ep = job
    cap = DEFAULT_MAX_DECISIONS
    sol = solve_episode(house, ep, cap)
    states = reachable_decision_states(ep, object_belief(ep, ep.r), cap)
    start = (ep.start_room, 1 << ep.start_room)
    rows = []

    def greedy_and_star(Q, current, bits):
        q_star = sol.q_values(current, bits)
        allowed = np.isfinite(q_star)
        greedy = int(np.argmax(np.where(allowed, Q[current, bits], -np.inf)))
        return greedy, q_star, allowed

    def record(n, Q):
        if n not in CHECKPOINTS:
            return
        errors, strict, tol = [], [], []
        for current, bits in states:
            greedy, q_star, allowed = greedy_and_star(Q, current, bits)
            errors.append(np.abs(Q[current, bits][allowed] - q_star[allowed]).max())
            strict.append(float(greedy == int(np.argmax(q_star))))
            tol.append(float(q_star[greedy] >= q_star[allowed].max() - TIE_TOLERANCE))
        greedy, q_star, _ = greedy_and_star(Q, *start)
        rows.append({"config": index, "episodes": n, "states": len(states),
                     "max_q_error": float(max(errors)),
                     "state_agreement": float(np.mean(strict)),
                     "state_agreement_tol": float(np.mean(tol)),
                     "first_agreement": float(greedy == int(np.argmax(q_star)))})

    q_learning(house, ep, cap, num_episodes=max(CHECKPOINTS), seed=index, on_episode=record)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--figures-only", action="store_true")
    a = p.parse_args()
    path = RESULTS_DIR / "e0" / "per_config.csv"
    if not a.figures_only:
        houses = load_pool("test")
        jobs = []
        for rho in RHOS:
            eps = make_test_episodes(houses, EpisodeConfig(rho=rho, kappa=1.0), 25, TEST_SEED)
            for i in range(CONFIGS_PER_RHO):  # spread over the 5,000 episodes of this rho
                jobs.append((len(jobs), *eps[i * 997 % len(eps)]))
        print(f"E0: {len(jobs)} configurations x {max(CHECKPOINTS)} Q-learning episodes")
        with multiprocessing.Pool() as pool:
            rows = [r for rs in pool.map(run_config, jobs) for r in rs]
        write_csv(path, rows)

    import csv

    with open(path) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    curve = []
    for n in CHECKPOINTS:
        sel = [r for r in rows if r["episodes"] == n]
        row = {"episodes": n}
        for k in ("max_q_error", "state_agreement", "state_agreement_tol", "first_agreement"):
            mean, half = t_interval([r[k] for r in sel])
            row[k], row[f"{k}_ci95"] = round(mean, 4), round(half, 4)
        row["max_q_error_worst"] = round(max(r["max_q_error"] for r in sel), 4)  # worst configuration
        curve.append(row)
    write_csv(RESULTS_DIR / "e0" / "curve.csv", curve)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["episodes"] for r in curve]
    # Drawn at the printed size of one IEEE column (3.5 in wide), so 7 pt here is 7 pt on paper,
    # and short enough (1.75 in) to keep its place in the page layout.
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
    axes[0].errorbar(x, [r["max_q_error"] for r in curve], yerr=[r["max_q_error_ci95"] for r in curve],
                     marker="o", markersize=2.5, capsize=1.5, label="mean")
    axes[0].plot(x, [r["max_q_error_worst"] for r in curve], "k:", marker=".", markersize=3, label="worst config.")
    axes[0].set_ylabel("largest |Q - Q*| (house-widths)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.008, 0.6)  # room at the bottom left for the legend
    axes[0].legend(fontsize=6.5, loc="lower left", handlelength=1.5, borderpad=0.3, labelspacing=0.2)
    for k, label in (("first_agreement", "first room"), ("state_agreement", "all states"),
                     ("state_agreement_tol", "all states, 0.01 ties")):
        axes[1].errorbar(x, [r[k] for r in curve], yerr=[r[f"{k}_ci95"] for r in curve], marker="o",
                         markersize=2.5, capsize=1.5, label=label)
    axes[1].set_ylabel("greedy choice = optimum")
    axes[1].set_ylim(0.3, 1.02)  # lowest interval end is 0.68; room below it for the legend
    axes[1].legend(fontsize=6.5, loc="lower right", handlelength=1.5, borderpad=0.3, labelspacing=0.2)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Q-learning episodes")
        ax.grid(alpha=0.3)
    fig.tight_layout(w_pad=0.6)
    save_figure(fig, "e0_qlearning")
    plt.rcParams.update(plt.rcParamsDefault)
    plt.close(fig)


if __name__ == "__main__":
    main()

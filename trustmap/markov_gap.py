"""Diagnostic: how much the observation hides about the start room (critique point 1).

This is a check of the Point 4a claim "the rows contain the true state", not a
result row and not a new experiment. It describes the 5 x 5 observation of the
v1-1M-results tag, before Q15 added the start-room flag (2026-11-20); its CSV
in results/diagnostics/ is the measurement that motivated Q15. With the flag,
tests/test_markov.py checks that the gap is gone.

Why the start room matters. When the claim is wrong, the object is placed among
the three rooms that are neither claimed nor the start room, by the habit
weights renormalized over those three (3c step 6, `optimum.object_belief`). So
the belief, and therefore the optimal room, can depend on which room was the
start. The observation shows only which rooms are searched, not which of them
was the start:

  - at the first decision the start room is the only searched room, and
  - at the second decision it is the searched room that is not the current one,
  - but at the third decision there are two searched rooms besides the current
    one, and nothing in the 5 x 5 observation says which of them was the start.

The memoryless MLP of 7b therefore cannot always tell two states apart that
need different actions (the observation is "aliased": two different true
states give the same observation).

What is measured, for every test episode (9b) and every way the episode can
reach a third decision with the claimed room still unsearched:

  - whether the optimal room changes if the other searched room had been the
    start ("disagree"), and
  - the regret, in meters, of taking the room that is optimal under the wrong
    start ("loss"), computed with the true belief.

Two summaries per rho:

  - share of such third-decision states where the two start hypotheses disagree,
    and the mean loss when they do (over all reachable states, the critique's
    measure);
  - an upper bound on the structural regret floor per episode: along the
    optimum's own path, the probability of reaching a disagreeing third
    decision times its loss (as if the agent always guessed wrong; a
    coin-flip guess gives half of it).

Run:  python -m trustmap.markov_gap [--rho 0.4 0.8]   (writes results/diagnostics/markov_gap.csv)
"""

import argparse
import csv
import dataclasses
import itertools
import multiprocessing

import numpy as np

from trustmap.evaluation import make_test_episodes
from trustmap.experiments import EPISODES_PER_HOUSE, RESULTS_DIR, TEST_RHOS, TEST_SEED, Condition, write_csv
from trustmap.house import NUM_ROOMS
from trustmap.optimum import OptimalSolution, object_belief
from trustmap.pool import load_pool


def _bits(rooms):
    return sum(1 << k for k in rooms)


def third_decision_states(episode):
    """(first room, second room) pairs that reach a third decision with the claim unsearched."""
    others = [k for k in range(NUM_ROOMS) if k not in (episode.start_room, episode.claimed_room)]
    return list(itertools.permutations(others, 2))


def analyse_episode(house, episode, max_decisions):
    """Per-state disagreement and loss, plus the upper bound along the optimum's path."""
    true_sol = OptimalSolution(house, object_belief(episode, episode.r), max_decisions)
    states = []
    alt_solutions = {}  # one solve per alternative start room
    for first, second in third_decision_states(episode):
        # Same observation, other hypothesis: `first` was the start and the real
        # start room was searched at the first decision.
        if first not in alt_solutions:
            alt = dataclasses.replace(episode, start_room=first)
            alt_solutions[first] = OptimalSolution(house, object_belief(alt, episode.r), max_decisions)
        alt_sol = alt_solutions[first]
        bits = _bits((episode.start_room, first, second))
        q_true = true_sol.q_values(second, bits)
        best_true = int(np.argmax(q_true))
        best_alt = int(np.argmax(alt_sol.q_values(second, bits)))
        loss = (q_true[best_true] - q_true[best_alt]) * house.max_distance
        states.append(((first, second), loss > 1e-9, loss))

    # Path of the optimum itself: which third-decision state it reaches, if any.
    belief = true_sol.belief
    bits, room = 1 << episode.start_room, episode.start_room
    path = []
    for _ in range(2):
        nxt = true_sol.best_room(room, bits)
        path.append(nxt)
        bits |= 1 << nxt
        room = nxt
    bound = 0.0
    if episode.claimed_room not in path:
        p_reach = 1.0 - belief[path].sum()  # object in neither of the first two rooms
        for (first, second), disagree, loss in states:
            if (first, second) == tuple(path) and disagree:
                bound = p_reach * loss
    return states, bound


def analyse_rho(rho):
    """One summary row for one rho, over the 5,000 E1 test episodes (9b)."""
    cfg = Condition("main").config(rho)
    episodes = make_test_episodes(load_pool("test"), cfg, EPISODES_PER_HOUSE, TEST_SEED)
    n_states = n_disagree = 0
    losses, bounds = [], []
    for house, ep in episodes:
        states, bound = analyse_episode(house, ep, cfg.max_decisions)
        n_states += len(states)
        for _, disagree, loss in states:
            if disagree:
                n_disagree += 1
                losses.append(loss)
        bounds.append(bound)
    return {
        "rho": rho,
        "third_decision_states": n_states,
        "share_disagree": round(n_disagree / n_states, 4),
        "mean_loss_when_disagree_m": round(float(np.mean(losses)), 3) if losses else 0.0,
        "episodes": len(episodes),
        "episodes_with_bound_gt0": int(np.sum(np.array(bounds) > 0)),
        "regret_floor_upper_bound_m": round(float(np.mean(bounds)), 4),
        "regret_floor_coin_flip_m": round(float(np.mean(bounds)) / 2, 4),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rho", type=float, nargs="+", help="only these rho values (default: all test values > 0)")
    a = p.parse_args()
    # rho = 0 is left out: r = 1, the claim is always right, so no third decision
    # is ever reached with the claimed room unsearched.
    rhos = a.rho or [rho for rho in TEST_RHOS if rho > 0.0]
    with multiprocessing.Pool() as pool:
        rows = pool.map(analyse_rho, rhos)
    out = RESULTS_DIR / "diagnostics" / "markov_gap.csv"
    if out.exists():  # keep rows of other rho values from earlier runs
        with open(out, newline="") as f:
            old = [r for r in csv.DictReader(f) if float(r["rho"]) not in rhos]
        rows = sorted(old + rows, key=lambda r: float(r["rho"]))
    for row in rows:
        print(row)
    write_csv(out, rows)


if __name__ == "__main__":
    main()

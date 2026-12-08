"""Shared machinery for the experiments E1-E3 (Point 9).

Every experiment follows the same recipe:
  1. draw the Point 9b test set for each rho: 25 episodes in each of the 200
     test houses (5,000 per rho), seed 200,000, identical for every method;
  2. solve the exact optimum of every episode once (8a), shared by all methods;
  3. let every method play every episode and keep one record per episode
     (regret, success, first-decision success, distance, and whether the
     first search was the claimed room);
  4. save the records to results/<experiment>/, so tables and figures can be
     redrawn at any time without evaluating again (Point 11a, 11c).

Reported numbers are the mean over training seeds with a 95% confidence
interval from the seed results (9b): a t-interval, mean +- t * sd / sqrt(n),
the range where the true average most likely lies given how much the seeds
disagree. Baselines have no training seed, so they get a single value.

The rho values of each experiment are evaluated in parallel processes.
"""

import csv
import multiprocessing
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from trustmap.baselines import BayesCalibrated, BayesNominal, GreedyMapFollower, NearestUnexplored, Random
from trustmap.cooccurrence import HABIT_STRENGTH, TARGETS
from trustmap.episode import DEFAULT_LAMBDA, DEFAULT_MAX_DECISIONS, EpisodeConfig
from trustmap.evaluation import evaluate, make_test_episodes, solve_all
from trustmap.observation import Variant
from trustmap.optimum import confidence_threshold, solve_episode
from trustmap.pool import load_pool

REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
RUNS_DIR = REPO / "runs"

TEST_RHOS = (0.0, 0.2, 0.4, 0.6, 0.8)  # 9a
EPISODES_PER_HOUSE = 25                # 9b: 25 x 200 test houses = 5,000 per rho
TEST_SEED = 200_000                    # 9b
RECORD_FIELDS = ("regret_m", "success", "success_first_decision", "distance_m", "followed")


@dataclass(frozen=True)
class Condition:
    """The dials of one test condition (kappa, lambda, placement); rho varies inside it.

    pool is the house pool the test episodes are drawn from: "test" (the 200
    test houses, 3a) for every result except the extra-houses row of Q25.
    """

    name: str
    kappa: float = 1.0
    lam: float = DEFAULT_LAMBDA
    placement: str = "table"
    pool: str = "test"

    def config(self, rho):
        return EpisodeConfig(rho=rho, kappa=self.kappa, lam=self.lam, placement=self.placement,
                             max_decisions=DEFAULT_MAX_DECISIONS)


@dataclass(frozen=True)
class Method:
    """One method to evaluate: a baseline (no seed) or a trained PPO run (one seed)."""

    key: str                  # e.g. "ppo_conf", "follower"
    label: str                # name in tables and figures
    seed: int | None = None   # training seed of a PPO run
    run_dir: Path | None = None
    variant: Variant | None = None
    kappa_hat: float | None = None  # Bayes-calibrated only (Q16): the fitted kappa
    checkpoint: str = "best_model.zip"  # PPO only: the selected checkpoint (7d), or final_model.zip (Q17b)


class Optimum:
    """Plays the exact optimum (true r, 8a). It is the regret-0 reference line, shown for its
    success and first-decision success (Q8: first-decision success is always shown next
    to the optimum's own value).

    It solves each episode when it first sees it and keeps that solution while the episode
    is played (about 5 ms per episode), so it needs nothing from the caller."""

    name = "Optimum"

    def __init__(self):
        self._episode = None
        self._solution = None

    def choose(self, search, rng):
        if search.episode is not self._episode:
            self._episode = search.episode
            self._solution = solve_episode(search.house, search.episode, search.max_decisions)
        return search.row_of_room(self._solution.best_room(search.current_room, search.searched_bits))


BASELINES = (
    Method("random", "Random"),
    Method("nearest", "Nearest-unexplored"),
    Method("follower", "Greedy map follower"),
    Method("bayes_nominal", "Bayes-nominal"),
)
OPTIMUM = Method("optimum", "Optimum")


def ppo_methods(key, label, variant_key, seeds, kappa=1.0, lam=DEFAULT_LAMBDA, placement="table",
                checkpoint="best_model.zip"):
    """Finished PPO runs under runs/ (evaluated with their best checkpoint, 7d, unless
    checkpoint="final_model.zip", the Q17b robustness row).

    A run counts only once training has finished (final_model.zip exists), so a
    run still in progress is never evaluated with an intermediate checkpoint.
    Missing or unfinished runs are reported and skipped.
    """
    from trustmap.train import VARIANTS, run_name

    out = []
    for s in seeds:
        run_dir = RUNS_DIR / run_name(variant_key, s, kappa, lam, placement)
        if (run_dir / "final_model.zip").exists():
            out.append(Method(key, label, s, run_dir, VARIANTS[variant_key], checkpoint=checkpoint))
        else:
            print(f"  missing or unfinished run {run_dir.name}, skipped")
    return out


# --------------------------------------------------------------- evaluation ---

# Methods that need no trained network, by Method.key.
POLICY_CLASSES = {
    "random": Random,
    "nearest": NearestUnexplored,
    "follower": GreedyMapFollower,
    "bayes_nominal": BayesNominal,
    "optimum": Optimum,
}


def _policy(method):
    """The policy object of a method: a baseline or the optimum, else the saved PPO network."""
    if method.key in POLICY_CLASSES:
        return POLICY_CLASSES[method.key]()
    if method.kappa_hat is not None:
        return BayesCalibrated(method.kappa_hat)
    import torch
    from sb3_contrib import MaskablePPO

    from trustmap.ppo import PPOPolicy

    torch.set_num_threads(1)
    return PPOPolicy(MaskablePPO.load(method.run_dir / method.checkpoint, device="cpu"), method.variant)


def episode_table(episodes, max_decisions, with_c_star):
    """Facts about each test episode, shared by all methods (used to split results)."""
    targets = np.array([TARGETS.index(ep.target) for _, ep in episodes])
    table = {
        "house_seed": np.array([h.seed for h, _ in episodes]),
        "target": targets,
        "weak_habit": np.array([HABIT_STRENGTH[TARGETS[t]] == "weak" for t in targets]),
        "c": np.array([ep.c for _, ep in episodes]),
        "r": np.array([ep.r for _, ep in episodes]),
        "claim_distance": np.array([h.distances[ep.start_room, ep.claimed_room] / h.max_distance
                                    for h, ep in episodes]),
        "house_max_distance_m": np.array([h.max_distance for h, _ in episodes]),
    }
    if with_c_star:
        c_star = [confidence_threshold(h, ep, max_decisions) for h, ep in episodes]
        table["c_star"] = np.array([np.nan if x is None else x for x in c_star])
    return table


def play_records(method, episodes, solutions, seed):
    """One record per episode for one method (the same play loop as validation, evaluation.evaluate)."""
    metrics = evaluate(_policy(method), episodes, DEFAULT_MAX_DECISIONS, solutions, seed)  # seed: only Random uses it
    rec = {f: np.array([getattr(m, f) for m in metrics], dtype=float) for f in RECORD_FIELDS if f != "followed"}
    rec["followed"] = np.array([m.first_room == ep.claimed_room for m, (_, ep) in zip(metrics, episodes)], dtype=float)
    return {f: rec[f] for f in RECORD_FIELDS}


def _evaluate_rho(job):
    condition, rho, methods, out_path, with_c_star, per_house = job
    cfg = condition.config(rho)
    episodes = make_test_episodes(load_pool(condition.pool), cfg, per_house, TEST_SEED)
    solutions = solve_all(episodes, cfg.max_decisions)
    data = {f"episode/{k}": v for k, v in episode_table(episodes, cfg.max_decisions, with_c_star).items()}
    for m in methods:
        for f, v in play_records(m, episodes, solutions, TEST_SEED).items():
            data[f"{m.key}/{m.seed}/{f}"] = v
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)
    return out_path


def _show(path):
    """Path relative to the repository when possible, for short log lines."""
    try:
        return path.relative_to(REPO)
    except ValueError:
        return path


def records_path(experiment, condition, rho):
    return RESULTS_DIR / experiment / f"{condition.name}_rho{rho:g}.npz"


def evaluate_condition(experiment, condition, rhos, methods, with_c_star=False, workers=None,
                       per_house=EPISODES_PER_HOUSE):
    """Evaluate all methods at every rho of one condition and save the records.

    per_house is 25 for every reported result (9b); tests use fewer.
    """
    jobs = [(condition, rho, methods, records_path(experiment, condition, rho), with_c_star, per_house)
            for rho in rhos]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    print(f"{experiment}/{condition.name}: {len(methods)} method runs x {len(rhos)} rho values, "
          f"{workers} processes")
    with multiprocessing.Pool(workers) as pool:
        for path in pool.imap_unordered(_evaluate_rho, jobs):
            print(f"  saved {_show(path)}")


# ----------------------------------------------------------- loading/stats ---

@dataclass
class Records:
    """Saved records of one condition at one rho."""

    episode: dict
    runs: dict = field(default_factory=dict)  # (method key, seed) -> {field: array}

    def seeds(self, key):
        return sorted(s for k, s in self.runs if k == key)

    def per_seed(self, key, fld, mask=None):
        """Mean of one field for every seed of a method (one value for a baseline)."""
        out = []
        for s in self.seeds(key):
            v = self.runs[(key, s)][fld]
            out.append(float(v[mask].mean() if mask is not None else v.mean()))
        return np.array(out)


def paired_per_seed(rec_a, key_a, rec_b, key_b, fld, mask=None):
    """Per-seed means of two PPO methods, paired by seed number (seed k with seed k).

    Only seeds that both have are kept, in increasing order, so a missing run
    drops its pair instead of shifting every later seed onto the wrong partner.
    Returns (a, b, seeds): two arrays of equal length and the seeds used.
    """
    seeds = sorted(set(rec_a.seeds(key_a)) & set(rec_b.seeds(key_b)))
    a = np.array([float(rec_a.runs[(key_a, s)][fld][mask].mean() if mask is not None
                        else rec_a.runs[(key_a, s)][fld].mean()) for s in seeds])
    b = np.array([float(rec_b.runs[(key_b, s)][fld][mask].mean() if mask is not None
                        else rec_b.runs[(key_b, s)][fld].mean()) for s in seeds])
    return a, b, seeds


def load_records(experiment, condition, rho):
    data = np.load(records_path(experiment, condition, rho))
    rec = Records({k.split("/", 1)[1]: data[k] for k in data.files if k.startswith("episode/")})
    for k in data.files:
        if k.startswith("episode/"):
            continue
        key, seed, fld = k.split("/")
        seed = None if seed == "None" else int(seed)
        rec.runs.setdefault((key, seed), {})[fld] = data[k]
    return rec


# Two-sided 95% t quantiles for n - 1 degrees of freedom (from a standard t table).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 24: 2.064, 29: 2.045}


def t_interval(values):
    """(mean, half-width) of a 95% t-interval over seed results; half-width 0 for a single value."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(values[0]), 0.0
    df = n - 1
    if df > 29:
        t = 1.96  # the t quantile is close to the normal one from here on
    else:
        t = _T95[max(k for k in _T95 if k <= df)]  # exact for 1-15 degrees of freedom
    return float(values.mean()), float(t * values.std(ddof=1) / np.sqrt(n))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {_show(path)}")


def save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    print(f"  wrote {_show(FIGURES_DIR / name)}.pdf/.png")

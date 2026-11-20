"""Fitting the map's calibration factor kappa from data (Q16, DECISIONS 2026-11-20).

Bayes-calibrated (E3's fifth method) does not know kappa. It estimates it from
episodes drawn like training episodes, where it can see both the displayed
confidence c and whether the claim turned out correct, and then plans exactly
with the corrected reliability r_hat = sigmoid(logit(c) / kappa_hat).

Why this works: the world shows c = sigmoid(kappa * logit(r)) and makes the
claim correct with probability r, so

    P(claim correct | c) = r = sigmoid(logit(c) / kappa).

That is a logistic regression with one input, x = logit(c), one weight
w = 1 / kappa and no intercept (no constant term added to w * x).

Logistic regression in plain words: we look for the weight w that makes the
observed outcomes (1 = claim correct, 0 = wrong) most probable when each
outcome is a coin with heads probability sigmoid(w * x). "Most probable" means
maximizing the log-likelihood L(w) = sum of y log p + (1 - y) log(1 - p). With
a single weight this is a 1-D smooth hill-climb; Newton's method (step =
slope / curvature) reaches the top in a handful of steps. kappa_hat = 1 / w.

Only episodes with 0 < c < 1 are used: at rho = 0 the map is perfect, c = 1
exactly and logit(c) is infinite.

    python -m trustmap.calibration          # prints the two fits used by E3
"""

import dataclasses
import math

import numpy as np

from trustmap.episode import DEFAULT_LAMBDA, EpisodeConfig
from trustmap.evaluation import make_episodes

FIT_EPISODES = 20_000        # Q16
FIT_SEED = 400_000           # fixed seed of the fit episodes, written to the results (Q16)
FIT_RHO_RANGE = (0.0, 0.8)   # as in training (9a)


def logit(p):
    return math.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def log_likelihood(w, x, y):
    """L(w) = sum of y log p + (1 - y) log(1 - p) with p = sigmoid(w x), computed without overflow."""
    z = w * x
    # log p = -log(1 + e^-z) and log(1 - p) = -log(1 + e^z)
    return float(-np.sum(y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(0.0, z)))


def fit_inverse_kappa(x, y, iterations=100):
    """Maximum-likelihood weight w of P(y = 1 | x) = sigmoid(w x), no intercept, by Newton's method.

    Newton's step can overshoot when the logits x are large (kappa = 3 makes
    them about three times larger), so a step is halved until it really raises
    L(w). L is concave (one hilltop), so this always ends at the maximum.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = 1.0  # start at "calibrated"
    current = log_likelihood(w, x, y)
    for _ in range(iterations):
        p = 0.5 * (1.0 + np.tanh(0.5 * w * x))       # sigmoid(w x), written so it cannot overflow
        slope = np.sum((y - p) * x)                  # dL/dw
        curvature = -np.sum(p * (1.0 - p) * x * x)   # d2L/dw2 (negative)
        step = -slope / curvature
        while True:
            candidate = log_likelihood(w + step, x, y)
            if candidate >= current or abs(step) < 1e-14:
                break
            step *= 0.5
        w += step
        current = candidate
        if abs(step) < 1e-12:
            break
    return float(w)


@dataclasses.dataclass(frozen=True)
class KappaFit:
    training_kappa: float  # kappa of the world the fit episodes come from
    kappa_hat: float       # fitted kappa
    episodes_used: int     # episodes with 0 < c < 1
    episodes_drawn: int
    seed: int


def fit_kappa(houses, training_kappa, num_episodes=FIT_EPISODES, seed=FIT_SEED,
              lam=DEFAULT_LAMBDA, placement="table"):
    """Fit kappa_hat on `num_episodes` training-like episodes (rho uniform in [0, 0.8], fresh each)."""
    config = EpisodeConfig(rho=0.0, kappa=training_kappa, lam=lam, placement=placement)
    episodes = make_episodes(houses, config, num_episodes, seed, rho_range=FIT_RHO_RANGE)
    usable = [ep for _, ep in episodes if 0.0 < ep.c < 1.0]
    x = [logit(ep.c) for ep in usable]
    y = [float(ep.claim_correct) for ep in usable]
    w = fit_inverse_kappa(x, y)
    return KappaFit(training_kappa, 1.0 / w, len(usable), num_episodes, seed)


def calibrated_reliability(c, kappa_hat):
    """r_hat = sigmoid(logit(c) / kappa_hat); c = 1 (a perfect map) stays 1, c = 0 stays 0."""
    if c >= 1.0 or c <= 0.0:
        return float(c)
    return sigmoid(logit(c) / kappa_hat)


def main():
    from trustmap.pool import load_pool

    houses = load_pool("train")
    for kappa in (1.0, 3.0):
        print(fit_kappa(houses, kappa))


if __name__ == "__main__":
    main()

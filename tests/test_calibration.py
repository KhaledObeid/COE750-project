"""Q16: the kappa fit of Bayes-calibrated recovers the true kappa, and the planner uses it."""

import numpy as np
import pytest

from conftest import random_house
from trustmap.baselines import BayesCalibrated, BayesNominal
from trustmap.calibration import calibrated_reliability, fit_inverse_kappa, fit_kappa, logit
from trustmap.episode import EpisodeConfig, generate_episode
from trustmap.evaluation import evaluate, make_episodes, solve_all


@pytest.fixture(scope="module")
def houses():
    rng = np.random.default_rng(5)
    return [random_house(rng) for _ in range(30)]


@pytest.mark.parametrize("kappa", [0.5, 1.0, 3.0])
def test_kappa_hat_close_to_true_kappa(houses, kappa):
    fit = fit_kappa(houses, kappa, num_episodes=20_000, seed=11)
    assert fit.kappa_hat == pytest.approx(kappa, rel=0.08)
    assert 0 < fit.episodes_used <= fit.episodes_drawn


def test_newton_fit_on_synthetic_logistic_data():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 50_000)
    y = rng.random(50_000) < 1 / (1 + np.exp(-x / 2.5))
    assert 1 / fit_inverse_kappa(x, y) == pytest.approx(2.5, rel=0.05)


def test_calibrated_reliability_inverts_the_miscalibration():
    for r in (0.2, 0.55, 0.9):
        c = 1 / (1 + np.exp(-3.0 * logit(r)))
        assert calibrated_reliability(c, 3.0) == pytest.approx(r)
    assert calibrated_reliability(1.0, 3.0) == 1.0


def test_bayes_calibrated_with_true_kappa_is_the_optimum(houses):
    # With kappa_hat = true kappa, r_hat = r, so it plays the optimum (regret 0);
    # with kappa_hat = 1 it is Bayes-nominal.
    eps = make_episodes(houses, EpisodeConfig(rho=0.4, kappa=3.0), 150, seed=2)
    sols = solve_all(eps, 3)
    exact = evaluate(BayesCalibrated(3.0), eps, 3, sols)
    assert max(m.regret_m for m in exact) == pytest.approx(0.0, abs=1e-9)
    as_nominal = evaluate(BayesCalibrated(1.0), eps, 3, sols)
    nominal = evaluate(BayesNominal(), eps, 3, sols)
    assert [m.regret_m for m in as_nominal] == [m.regret_m for m in nominal]

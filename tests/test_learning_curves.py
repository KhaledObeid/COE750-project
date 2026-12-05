"""Learning curves (Point 7d): averaging the saved validation curves over seeds."""

import numpy as np
import pytest

from trustmap import learning_curves as lc
from trustmap.experiments import RUNS_DIR


def curve(regrets):
    """A made-up validation curve checked every 50,000 decisions."""
    return {50_000 * i: {"regret_m": r, "success": 0.9} for i, r in enumerate(regrets)}


def test_mean_and_t_interval_over_seeds():
    rows = lc.aggregate([curve([10.0, 1.0]), curve([12.0, 2.0])])
    assert [r["decisions"] for r in rows] == [0, 50_000]
    assert rows[1]["seeds"] == 2 and rows[1]["regret_m"] == 1.5
    # Two seeds: 1 degree of freedom, t = 12.706.
    assert rows[1]["regret_m_ci95"] == pytest.approx(12.706 * np.std([1.0, 2.0], ddof=1) / np.sqrt(2), abs=1e-4)
    assert rows[1]["success_ci95"] == 0.0


def test_runs_checked_at_different_points_are_refused():
    with pytest.raises(ValueError):
        lc.aggregate([curve([10.0, 1.0]), curve([10.0, 1.0, 0.5])])


@pytest.mark.skipif(not (RUNS_DIR / "conf_kappa1_lam0.5_table_seed0" / "validation_curve.csv").exists(),
                    reason="the trained runs are not in runs/")
def test_saved_runs_give_61_checks_per_group():
    pytest.importorskip("sb3_contrib")
    rows = lc.group_rows(lc.MAIN + lc.EXTRA)
    for key, *_, seeds, _ in lc.MAIN + lc.EXTRA:
        pts = [r for r in rows if r["group"] == key]
        assert len(pts) == 61 and pts[-1]["decisions"] == 3_000_000 and pts[0]["seeds"] == len(seeds)
        assert pts[-1]["regret_m"] < pts[0]["regret_m"]  # every group learned something

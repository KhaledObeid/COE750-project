"""PPO training smoke test and reproducibility (Point 7d). Skipped if sb3-contrib is not installed.

One short run (one rollout of 8 x 2,048 decisions, on the stand-in "smoke"
houses) checks that training starts, writes its files and saves checkpoints.
A second run with the same seed must give the same validation curve, which
is what "a seed fixes all the randomness of one run" (7d) promises.
"""

import csv

import pytest

pytest.importorskip("sb3_contrib")

from trustmap.observation import Variant  # noqa: E402
from trustmap.train import train  # noqa: E402


def _curve(run_dir):
    with open(run_dir / "validation_curve.csv", newline="") as f:
        return [(int(r["decisions"]), float(r["regret_m"])) for r in csv.DictReader(f)]


def test_short_training_run_is_reproducible(tmp_path):
    kwargs = dict(houses="smoke", total_decisions=16_384, eval_every=8_192, validation_episodes=50, verbose=0)
    a = train(Variant.CONF, seed=7, out_root=tmp_path / "a", **kwargs)
    b = train(Variant.CONF, seed=7, out_root=tmp_path / "b", **kwargs)
    for run in (a, b):
        for name in ("best_model.zip", "final_model.zip", "config.json", "validation_curve.csv"):
            assert (run / name).exists()
    curve = _curve(a)
    assert len(curve) >= 2  # untrained point plus at least one check during training
    assert curve == _curve(b)

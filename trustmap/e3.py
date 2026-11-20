"""E3: calibration study, the 2 x 2 of Point 9d, for H3.

    python -m trustmap.e3                    # evaluate, then write the table and figure
    python -m trustmap.e3 --figures-only

PPO-Conf trained at kappa 1 (5 seeds) and at kappa 3 (3 seeds) are each tested
at kappa 1 and kappa 3; Bayes-nominal (which takes c at face value) is tested
at both. Bayes-calibrated (Q16) is the same planner with c corrected by a
kappa_hat fitted on 20,000 training-like episodes (calibration.py), one fit
at training kappa 1 and one at training kappa 3, each tested at both kappas;
the fits (kappa_hat, episodes used, seed) go to results/e3/kappa_fit.csv. rho in {0.2, 0.4, 0.6, 0.8}: at rho = 0 every map shows c = 1 whatever
kappa is, so it is left out. The matching cells (train kappa = test kappa)
show absorption of a consistently dishonest confidence; the crossed cells
show what happens when the dishonesty changes.

Fallback (Point 1, 9d): if the kappa-3 runs do not exist, the table and figure
contain only the kappa-1 policy tested at kappa 1 and 3 (evaluation-only E3).
Outputs: results/e3/table.csv, results/e3/kappa_fit.csv, results/figures/e3_calibration.
"""

import argparse

import numpy as np

from trustmap.experiments import (
    OPTIMUM,
    RESULTS_DIR,
    Condition,
    Method,
    evaluate_condition,
    load_records,
    ppo_methods,
    records_path,
    save_figure,
    t_interval,
    write_csv,
)

RHOS = (0.2, 0.4, 0.6, 0.8)
TEST_CONDITIONS = (Condition("test_kappa1", kappa=1.0), Condition("test_kappa3", kappa=3.0))
LABELS = {"ppo_conf_train1": "PPO-Conf trained kappa 1", "ppo_conf_train3": "PPO-Conf trained kappa 3",
          "bayes_calibrated_train1": "Bayes-calibrated fitted at kappa 1",
          "bayes_calibrated_train3": "Bayes-calibrated fitted at kappa 3",
          "bayes_nominal": "Bayes-nominal", "optimum": "Optimum"}
FIT_PATH = RESULTS_DIR / "e3" / "kappa_fit.csv"


def kappa_fits():
    """Fit kappa_hat at training kappa 1 and 3 (Q16) and write them to results/e3/kappa_fit.csv."""
    from trustmap.calibration import fit_kappa
    from trustmap.pool import load_pool

    houses = load_pool("train")
    fits = [fit_kappa(houses, kappa) for kappa in (1.0, 3.0)]
    write_csv(FIT_PATH, [{"training_kappa": f.training_kappa, "kappa_hat": round(f.kappa_hat, 4),
                          "episodes_used": f.episodes_used, "episodes_drawn": f.episodes_drawn,
                          "seed": f.seed} for f in fits])
    for f in fits:
        print(f"  kappa fit: training kappa {f.training_kappa:g} -> kappa_hat {f.kappa_hat:.4f} "
              f"({f.episodes_used} of {f.episodes_drawn} episodes, seed {f.seed})")
    return {f.training_kappa: f.kappa_hat for f in fits}


def methods(fits):
    return [
        *ppo_methods("ppo_conf_train1", LABELS["ppo_conf_train1"], "conf", range(5), kappa=1.0),
        *ppo_methods("ppo_conf_train3", LABELS["ppo_conf_train3"], "conf", range(3), kappa=3.0),
        Method("bayes_calibrated_train1", LABELS["bayes_calibrated_train1"], kappa_hat=fits[1.0]),
        Method("bayes_calibrated_train3", LABELS["bayes_calibrated_train3"], kappa_hat=fits[3.0]),
        Method("bayes_nominal", "Bayes-nominal"),
        OPTIMUM,
    ]


def table_rows():
    rows = []
    for cond in TEST_CONDITIONS:
        for rho in RHOS:
            if not records_path("e3", cond, rho).exists():
                continue
            rec = load_records("e3", cond, rho)
            for key in LABELS:
                if not rec.seeds(key):
                    continue
                mean, half = t_interval(rec.per_seed(key, "regret_m"))
                succ, succ_half = t_interval(rec.per_seed(key, "success"))
                rows.append({"test_kappa": cond.kappa, "rho": rho, "method": LABELS[key],
                             "seeds": 0 if rec.seeds(key) == [None] else len(rec.seeds(key)),
                             "regret_m": round(mean, 4), "regret_m_ci95": round(half, 4),
                             "success": round(succ, 4), "success_ci95": round(succ_half, 4)})
    return rows


def figure(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, kappa in zip(axes, (1.0, 3.0)):
        for label in ("PPO-Conf trained kappa 1", "PPO-Conf trained kappa 3", "Bayes-nominal",
                      LABELS["bayes_calibrated_train1"], LABELS["bayes_calibrated_train3"]):
            pts = [r for r in rows if r["test_kappa"] == kappa and r["method"] == label]
            if not pts:
                continue
            x = np.array([r["rho"] for r in pts])
            y = np.array([r["regret_m"] for r in pts])
            h = np.array([r["regret_m_ci95"] for r in pts])
            style = "-o" if label.startswith("PPO") else ":^" if label.startswith("Bayes-cal") else "--s"
            line, = ax.plot(x, y, style, markersize=4, label=label)
            if h.any():
                ax.fill_between(x, y - h, y + h, color=line.get_color(), alpha=0.2)
        ax.set_title(f"tested at kappa = {kappa:g}", fontsize=10)
        ax.set_xlabel("corruption level rho")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("decision regret (m)")
    axes[0].legend(fontsize=8)
    save_figure(fig, "e3_calibration")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--figures-only", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    if not a.figures_only:
        fits = kappa_fits()
        for cond in TEST_CONDITIONS:
            evaluate_condition("e3", cond, RHOS, methods(fits), workers=a.workers)
    rows = table_rows()
    write_csv(RESULTS_DIR / "e3" / "table.csv", rows)
    figure(rows)


if __name__ == "__main__":
    main()

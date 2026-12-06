"""E3: calibration study (Point 9d, extended to 3 x 3 by Q24), for H3.

    python -m trustmap.e3                    # evaluate, then write the table and figure
    python -m trustmap.e3 --figures-only

PPO-Conf trained at kappa 0.5, 1 and 3 (5 seeds each) is tested at kappa 0.5,
1 and 3. kappa scales the odds of the true reliability r when the map shows
its confidence, c = sigmoid(kappa * logit(r)): kappa = 1 is an honest map,
kappa = 3 an overconfident one (a true 0.6 is shown as 0.77) and kappa = 0.5
an underconfident one (a true 0.6 is shown as 0.55). The locked 9d design was
the 2 x 2 of kappa 1 and 3; Q24 (Khaled, 2026-12-06) added kappa 0.5.

Bayes-nominal (which takes c at face value) is tested at every kappa.
Bayes-calibrated (Q16) is the same planner with c corrected by a kappa_hat
fitted on 20,000 training-like episodes (calibration.py), one fit per training
kappa, each tested at every kappa; the fits (kappa_hat, episodes used, seed)
go to results/e3/kappa_fit.csv. rho in {0.2, 0.4, 0.6, 0.8}: at rho = 0 every
map shows c = 1 whatever kappa is, so it is left out. The matching cells
(train kappa = test kappa) show absorption of a consistently dishonest
confidence; the crossed cells show what happens when the dishonesty changes.

Missing training runs are skipped (ppo_methods), so the table and figure
contain whatever has been trained.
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
KAPPAS = (0.5, 1.0, 3.0)  # training kappas and test kappas (Q24)
SEEDS = range(5)
TEST_CONDITIONS = tuple(Condition(f"test_kappa{k:g}", kappa=k) for k in KAPPAS)


def ppo_label(kappa):
    return f"PPO-Conf trained kappa {kappa:g}"


def calibrated_label(kappa):
    return f"Bayes-calibrated fitted at kappa {kappa:g}"


# method key -> label, in table order
LABELS = {**{f"ppo_conf_train{k:g}": ppo_label(k) for k in KAPPAS},
          **{f"bayes_calibrated_train{k:g}": calibrated_label(k) for k in KAPPAS},
          "bayes_nominal": "Bayes-nominal", "optimum": "Optimum"}
FIT_PATH = RESULTS_DIR / "e3" / "kappa_fit.csv"


def kappa_fits():
    """Fit kappa_hat at every training kappa (Q16, Q24) and write them to results/e3/kappa_fit.csv."""
    from trustmap.calibration import fit_kappa
    from trustmap.pool import load_pool

    houses = load_pool("train")
    fits = [fit_kappa(houses, kappa) for kappa in KAPPAS]
    write_csv(FIT_PATH, [{"training_kappa": f.training_kappa, "kappa_hat": round(f.kappa_hat, 4),
                          "episodes_used": f.episodes_used, "episodes_drawn": f.episodes_drawn,
                          "seed": f.seed} for f in fits])
    for f in fits:
        print(f"  kappa fit: training kappa {f.training_kappa:g} -> kappa_hat {f.kappa_hat:.4f} "
              f"({f.episodes_used} of {f.episodes_drawn} episodes, seed {f.seed})")
    return {f.training_kappa: f.kappa_hat for f in fits}


def methods(fits):
    out = []
    for k in KAPPAS:
        out += ppo_methods(f"ppo_conf_train{k:g}", ppo_label(k), "conf", SEEDS, kappa=k)
    for k in KAPPAS:
        out.append(Method(f"bayes_calibrated_train{k:g}", calibrated_label(k), kappa_hat=fits[k]))
    return out + [Method("bayes_nominal", "Bayes-nominal"), OPTIMUM]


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

    # One panel per test kappa. Colour = training kappa (the same colour for the
    # PPO policy and the Bayes-calibrated fit at that kappa), solid = PPO-Conf,
    # dotted = Bayes-calibrated, dashed grey = Bayes-nominal.
    colours = {0.5: "tab:green", 1.0: "tab:blue", 3.0: "tab:red"}
    fig, axes = plt.subplots(1, len(KAPPAS), figsize=(13, 3.8), sharey=True)
    for ax, kappa in zip(axes, KAPPAS):
        series = [(ppo_label(k), "-o", colours[k]) for k in KAPPAS]
        series += [(calibrated_label(k), ":^", colours[k]) for k in KAPPAS]
        series += [("Bayes-nominal", "--s", "grey")]
        for label, style, colour in series:
            pts = [r for r in rows if r["test_kappa"] == kappa and r["method"] == label]
            if not pts:
                continue
            x = np.array([r["rho"] for r in pts])
            y = np.array([r["regret_m"] for r in pts])
            h = np.array([r["regret_m_ci95"] for r in pts])
            ax.plot(x, y, style, color=colour, markersize=4, label=label)
            if h.any():
                ax.fill_between(x, y - h, y + h, color=colour, alpha=0.2)
        ax.set_title(f"tested at kappa = {kappa:g}", fontsize=10)
        ax.set_xlabel("corruption level rho")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("decision regret (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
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

"""Learning curves of the 28 trained runs (Point 7d): validation regret against decisions trained.

    python -m trustmap.learning_curves

During training every run paused every 50,000 decisions, played the same
1,000 validation-house episodes with greedy actions, and wrote the mean
decision regret to runs/<run>/validation_curve.csv (train.ValidationCallback).
The checkpoint with the lowest validation regret is the one tested (7d). This
script only reads those saved files; it trains and evaluates nothing.

For each group of runs (one variant, several seeds) it gives, at every check,
the mean over seeds and a 95% t-interval from the seed results, the same
interval as every other result (9b, experiments.t_interval).

  (a) the three main variants (kappa 1, lambda 0.5, table placement), 5 seeds each
  (b) the extra rows: PPO-Conf trained at kappa 0.5 and at kappa 3 (5 seeds each,
      Q24) and PPO-Conf trained with uniform placement (3 seeds). Each is
      validated in its own world (its own kappa or placement, Q7), so its curve
      is not on the same footing as (a).

Outputs: results/training/learning_curves.csv and results/figures/learning_curves.
"""

import csv

import numpy as np

from trustmap.episode import DEFAULT_LAMBDA
from trustmap.experiments import RESULTS_DIR, RUNS_DIR, save_figure, t_interval, write_csv

FIELDS = ("regret_m", "success")  # columns of validation_curve.csv that are summarized

# (key, label, variant key, kappa, placement, seeds). Colors are fixed per group,
# never cycled: PPO-Conf blue and PPO-Binary orange as in the E2 and E3 figures.
# Each panel's colors were checked for color-blind separation (OKLab delta E,
# Machado 2009 simulation): (a) at least 19.8 between any two, (b) 17.2 before the
# kappa-0.5 group (purple, Q24) was added; that color was not re-checked.
MAIN = (
    ("ppo_conf", "PPO-Conf", "conf", 1.0, "table", range(5), "#1f77b4"),
    ("ppo_binary", "PPO-Binary", "binary", 1.0, "table", range(5), "#ff7f0e"),
    ("ppo_noprior", "PPO-NoPrior", "noprior", 1.0, "table", range(5), "#17becf"),
)
EXTRA = (
    ("ppo_conf_kappa0.5", "PPO-Conf, trained at kappa 0.5", "conf", 0.5, "table", range(5), "#9467bd"),
    ("ppo_conf_kappa3", "PPO-Conf, trained at kappa 3", "conf", 3.0, "table", range(5), "#2ca02c"),
    ("ppo_conf_uniform", "PPO-Conf, uniform placement", "conf", 1.0, "uniform", range(3), "#e377c2"),
)


def load_curve(run_dir):
    """{decisions: {field: value}} from one run's validation_curve.csv."""
    path = run_dir / "validation_curve.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; train the run first (python -m trustmap.train_all)")
    with open(path, newline="") as f:
        return {int(r["decisions"]): {k: float(r[k]) for k in FIELDS} for r in csv.DictReader(f)}


def aggregate(curves):
    """Mean and 95% t-interval over seeds at every check.

    curves: one {decisions: {field: value}} per seed. All seeds must have been
    checked at the same numbers of decisions (every run validates every 50,000).
    Returns a list of rows: decisions, seeds, then <field> and <field>_ci95.
    """
    checks = sorted(curves[0])
    for c in curves[1:]:
        if sorted(c) != checks:
            raise ValueError("the runs were not validated at the same numbers of decisions")
    rows = []
    for d in checks:
        row = {"decisions": d, "seeds": len(curves)}
        for f in FIELDS:
            mean, half = t_interval([c[d][f] for c in curves])
            row[f] = round(mean, 4)
            row[f"{f}_ci95"] = round(half, 4)
        rows.append(row)
    return rows


def group_rows(groups):
    """CSV rows of every group: key, label, then the aggregated curve."""
    from trustmap.train import run_name  # imported here: train.py needs the RL libraries, aggregate() does not

    rows = []
    for key, label, variant_key, kappa, placement, seeds, _ in groups:
        curves = [load_curve(RUNS_DIR / run_name(variant_key, s, kappa, DEFAULT_LAMBDA, placement)) for s in seeds]
        rows += [{"group": key, "label": label, **r} for r in aggregate(curves)]
    return rows


def figure(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    panels = ((axes[0], MAIN, "(a) main variants, 5 seeds each"),
              (axes[1], EXTRA, "(b) extra rows, 3 seeds each (validated in their own world)"))
    for ax, groups, title in panels:
        final = {key: [r for r in rows if r["group"] == key][-1]["regret_m"] for key, *_ in groups}
        lowest = min(final, key=final.get)
        for key, label, *_, color in groups:
            pts = [r for r in rows if r["group"] == key]
            x = np.array([r["decisions"] for r in pts]) / 1e6
            y = np.array([r["regret_m"] for r in pts])
            h = np.array([r["regret_m_ci95"] for r in pts])
            ax.plot(x, y, "-", color=color, linewidth=1.5, label=label)
            # The y-axis is logarithmic, so a band edge must stay above zero.
            ax.fill_between(x, np.maximum(y - h, 1e-2), y + h, color=color, alpha=0.2, linewidth=0)
            # Direct label at the end of the curve (text in black, the line carries the color);
            # the lowest curve of a panel is labelled below its line so labels never overlap a curve.
            below = key == lowest
            ax.annotate(f"{label}: {y[-1]:.2f} m", (x[-1], y[-1]), xytext=(-4, -6 if below else 5),
                        textcoords="offset points", ha="right", va="top" if below else "bottom", fontsize=7)
        ax.set_yscale("log")
        # Plain numbers instead of powers of ten, so values can be read off the axis.
        ax.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0.15, 15)
        ax.set_xlabel("training decisions (millions)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("validation regret (m, log scale)")
    save_figure(fig, "learning_curves")
    plt.close(fig)


def main():
    rows = group_rows(MAIN + EXTRA)
    write_csv(RESULTS_DIR / "training" / "learning_curves.csv", rows)
    figure(rows)


if __name__ == "__main__":
    main()

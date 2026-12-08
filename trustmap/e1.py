"""E1: main comparison across rho (Point 9a, 9b), with H1 and H4 (Point 10a).

    python -m trustmap.e1                    # evaluate, then write tables and figures
    python -m trustmap.e1 --figures-only     # redraw from the saved records

Conditions:
  main     kappa 1, lambda 0.5, table placement. Methods: the four baselines, the
           optimum (reference), PPO-Conf, PPO-Binary and PPO-NoPrior (5 seeds each).
           The records also hold c* of every episode, used by E2.
  uniform  the uniform-placement ablation row (3b): world with no commonsense,
           baselines plus PPO-Conf trained with placement = uniform (3 seeds;
           PPO-Conf only, Q10b).
  lam0, lam1  lambda sensitivity row (3c, Q10a): evaluation only. The main
           policies trained at lambda 0.5 (all three variants, 5 seeds) are
           tested at lambda 0 and 1; nothing is trained for this row.
           Run with --condition lam0 lam1.
  final    checkpoint robustness row (Q17b): at rho = 0.4 only, the main
           policies (all three variants, 5 seeds) evaluated with their final
           checkpoint (final_model.zip) instead of the one selected by
           validation regret (best_model.zip), on the same paired test
           episodes. Written to final_checkpoint.csv next to the selected one.

Outputs (results/e1/): one records file per condition and rho, table.csv
(mean and 95% half-width per method, rho and metric), h4.csv,
final_checkpoint.csv; figures
results/figures/e1_regret and h4_habit_gap.
"""

import argparse

import numpy as np

from trustmap.experiments import (
    BASELINES,
    OPTIMUM,
    TEST_RHOS,
    Condition,
    evaluate_condition,
    load_records,
    paired_per_seed,
    ppo_methods,
    records_path,
    save_figure,
    t_interval,
    write_csv,
)

CONDITIONS = {
    "main": Condition("main"),
    "uniform": Condition("uniform", placement="uniform"),
    "lam0": Condition("lam0", lam=0.0),
    "lam1": Condition("lam1", lam=1.0),
    "final": Condition("final"),  # same world as main; final checkpoints (Q17b)
    # Q25: same world and methods as main, on 1,000 more unseen test houses
    # (seeds 200,200-201,199), 25 episodes each. Run it with --condition extra_houses.
    "extra_houses": Condition("extra_houses", pool="test_extra"),
}
FINAL_RHO = 0.4  # Q17b
METRICS = ("regret_m", "success", "success_first_decision", "distance_m")
PPO_MAIN = (("ppo_conf", "PPO-Conf", "conf"), ("ppo_binary", "PPO-Binary", "binary"),
            ("ppo_noprior", "PPO-NoPrior", "noprior"))


def methods_for(name):
    if name == "final":
        return [m for key, label, vk in PPO_MAIN
                for m in ppo_methods(key, label, vk, range(5), checkpoint="final_model.zip")]
    if name == "uniform":
        return [*BASELINES, OPTIMUM, *ppo_methods("ppo_conf", "PPO-Conf (uniform)", "conf", range(3),
                                                   placement="uniform")]
    methods = [*BASELINES, OPTIMUM]
    for key, label, vk in PPO_MAIN:
        methods += ppo_methods(key, label, vk, range(5))
    return methods


LABELS = {"random": "Random", "nearest": "Nearest-unexplored", "follower": "Greedy map follower",
          "bayes_nominal": "Bayes-nominal", "optimum": "Optimum", "ppo_conf": "PPO-Conf",
          "ppo_binary": "PPO-Binary", "ppo_noprior": "PPO-NoPrior"}
ORDER = ("random", "nearest", "follower", "bayes_nominal", "ppo_noprior", "ppo_binary", "ppo_conf", "optimum")


def table_rows(condition):
    rows = []
    for rho in TEST_RHOS:
        rec = load_records("e1", condition, rho)
        keys = sorted({k for k, _ in rec.runs}, key=lambda k: ORDER.index(k) if k in ORDER else 99)
        for key in keys:
            row = {"condition": condition.name, "rho": rho, "method": LABELS.get(key, key),
                   "seeds": len(rec.seeds(key)) if rec.seeds(key) != [None] else 0}
            for m in METRICS:
                mean, half = t_interval(rec.per_seed(key, m))
                row[m] = round(mean, 4)
                row[f"{m}_ci95"] = round(half, 4)
            rows.append(row)
    return rows


def h4_rows():
    """H4: PPO-NoPrior regret minus PPO-Conf regret, for weak- and strong-habit targets.

    Seeds are paired by seed number (NoPrior seed k with Conf seed k); the
    interval is a t-interval over these paired differences.
    """
    rows = []
    main = CONDITIONS["main"]
    for rho in TEST_RHOS:
        rec = load_records("e1", main, rho)
        for group, mask in (("weak habit", rec.episode["weak_habit"]), ("strong habit", ~rec.episode["weak_habit"])):
            noprior, conf, seeds = paired_per_seed(rec, "ppo_noprior", rec, "ppo_conf", "regret_m", mask)
            n = len(seeds)
            mean, half = t_interval(noprior - conf)
            rows.append({"rho": rho, "group": group, "pairs": n, "gap_m": round(mean, 4),
                         "gap_ci95": round(half, 4), "episodes": int(mask.sum())})
    return rows


def final_checkpoint_rows():
    """Q17b: E1 at rho = 0.4 with the selected (best validation regret) and the final checkpoint.

    Both are evaluated on the same 5,000 paired test episodes; final - selected
    is a t-interval over the per-seed differences (seed k with seed k).
    """
    selected = load_records("e1", CONDITIONS["main"], FINAL_RHO)
    final = load_records("e1", CONDITIONS["final"], FINAL_RHO)
    rows = []
    for key, label, _ in PPO_MAIN:
        sel, fin = selected.per_seed(key, "regret_m"), final.per_seed(key, "regret_m")
        sel_paired, fin_paired, seeds = paired_per_seed(selected, key, final, key, "regret_m")
        n = len(seeds)
        s_mean, s_half = t_interval(sel)
        f_mean, f_half = t_interval(fin)
        d_mean, d_half = t_interval(fin_paired - sel_paired)
        rows.append({"rho": FINAL_RHO, "method": label, "seeds": n,
                     "selected_regret_m": round(s_mean, 4), "selected_regret_m_ci95": round(s_half, 4),
                     "final_regret_m": round(f_mean, 4), "final_regret_m_ci95": round(f_half, 4),
                     "final_minus_selected_m": round(d_mean, 4), "final_minus_selected_ci95": round(d_half, 4)})
    return rows


def figures(rows, h4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = [r for r in rows if r["condition"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metric, title in ((axes[0], "regret_m", "Decision regret (m, lower is better)"),
                              (axes[1], "success", "Success rate")):
        for label in dict.fromkeys(r["method"] for r in main):
            pts = [r for r in main if r["method"] == label]
            x = np.array([r["rho"] for r in pts])
            y = np.array([r[metric] for r in pts])
            h = np.array([r[f"{metric}_ci95"] for r in pts])
            style = "-o" if label.startswith("PPO") else "--s" if label != "Optimum" else ":"
            line, = ax.plot(x, y, style, label=label, markersize=4)
            if h.any():
                ax.fill_between(x, y - h, y + h, color=line.get_color(), alpha=0.2)
        ax.set_xlabel("corruption level rho")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    # One legend for both panels, below them, so it covers no line.
    handles, labels = axes[0].get_legend_handles_labels()
    # The bottom 15% of the figure is kept free for it; the total height stays that of the old figure.
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save_figure(fig, "e1_regret")
    plt.close(fig)

    slide_h1_figure(main, plt)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    width = 0.07
    for i, group in enumerate(("strong habit", "weak habit")):
        pts = [r for r in h4 if r["group"] == group]
        x = np.array([r["rho"] for r in pts]) + (i - 0.5) * width
        ax.bar(x, [r["gap_m"] for r in pts], width, yerr=[r["gap_ci95"] for r in pts], capsize=3, label=group)
    ax.set_xlabel("corruption level rho")
    ax.set_ylabel("regret(PPO-NoPrior) - regret(PPO-Conf) (m)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    save_figure(fig, "h4_habit_gap")
    plt.close(fig)


# Slide colors of the H1 chart (the deck's palette); baselines without seeds have no band.
SLIDE_H1 = (("Nearest-unexplored", "#A9B8BF"), ("PPO-NoPrior", "#667784"), ("Greedy map follower", "#D9573A"),
            ("PPO-Binary", "#E9A93B"), ("PPO-Conf", "#2F7F79"))


def slide_h1_figure(main, plt):
    """H1 regret chart for the slides: the five agents of the slide, with 95% t-interval bands over seeds."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, color in SLIDE_H1:
        pts = [r for r in main if r["method"] == label]
        x = np.array([r["rho"] for r in pts])
        y = np.array([r["regret_m"] for r in pts])
        h = np.array([r["regret_m_ci95"] for r in pts])
        ax.plot(x, y, "-o", color=color, label=label, markersize=5, linewidth=2)
        if h.any():
            ax.fill_between(x, y - h, y + h, color=color, alpha=0.25, linewidth=0)
    ax.set_xlabel("corruption level \u03c1 (how often the map is wrong)", fontsize=11)
    ax.set_ylabel("regret above the optimum (m)", fontsize=11)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=10, frameon=False)
    ax.text(0.5, -0.42, "shaded: 95% t-interval over 5 training seeds (at most \u00b10.11 m, so mostly hidden by the line)",
            transform=ax.transAxes, ha="center", fontsize=8, color="#667784")
    save_figure(fig, "e1_regret_slide")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", nargs="+", choices=list(CONDITIONS), default=["main", "uniform", "final"])
    p.add_argument("--figures-only", action="store_true", help="skip evaluation, redraw from saved records")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()

    if not a.figures_only:
        for name in a.condition:
            cond = CONDITIONS[name]
            rhos = (FINAL_RHO,) if name == "final" else TEST_RHOS
            evaluate_condition("e1", cond, rhos, methods_for(name), with_c_star=(name == "main"),
                               workers=a.workers)

    from trustmap.experiments import RESULTS_DIR

    names = [n for n in CONDITIONS if all(records_path("e1", CONDITIONS[n], r).exists() for r in TEST_RHOS)]
    rows = [row for n in names for row in table_rows(CONDITIONS[n])]
    write_csv(RESULTS_DIR / "e1" / "table.csv", rows)
    h4 = h4_rows()
    write_csv(RESULTS_DIR / "e1" / "h4.csv", h4)
    if records_path("e1", CONDITIONS["final"], FINAL_RHO).exists():
        write_csv(RESULTS_DIR / "e1" / "final_checkpoint.csv", final_checkpoint_rows())
    figures(rows, h4)


if __name__ == "__main__":
    main()

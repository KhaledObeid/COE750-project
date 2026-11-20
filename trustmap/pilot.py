"""Training-length pilot (Q17a, DECISIONS 2026-11-20): choose the length L of all 21 runs.

    python -m trustmap.train --variant noprior --seed 0 --total-decisions 5000000 --out runs_pilot
    python -m trustmap.pilot          # applies the rule, writes results/pilot/ and the figure

The pilot is PPO-NoPrior, seed 0, kappa 1, lambda 0.5, table, trained to
5,000,000 decisions with the usual validation check every 50,000 decisions,
kept apart from the results (runs_pilot/).

Rule: L is the shortest of 2,000,000, 3,000,000 and 5,000,000 decisions at
which the validation curve is flat, meaning that the mean validation regret
of the 10 checks in the last 500,000 decisions before L (at L - 450,000, ...,
L) is less than 0.05 m below the mean of the 10 checks before those
(L - 950,000, ..., L - 500,000). If none qualifies, L = 5,000,000 and the
report states that PPO-NoPrior was still improving.
"""

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PILOT_CURVE = REPO / "runs_pilot" / "noprior_kappa1_lam0.5_table_seed0" / "validation_curve.csv"
OUT_DIR = REPO / "results" / "pilot"
CANDIDATES = (2_000_000, 3_000_000, 5_000_000)
EVERY = 50_000
WINDOW = 10            # checks per window (500,000 decisions)
FLAT_M = 0.05          # meters


def load_curve(path=PILOT_CURVE):
    with open(path) as fh:
        return {int(r["decisions"]): float(r["regret_m"]) for r in csv.DictReader(fh)}


def window_means(curve, length):
    """(mean of the 10 checks before those, mean of the last 10 checks up to `length`)."""
    last = [curve[length - k * EVERY] for k in range(WINDOW)]
    before = [curve[length - (WINDOW + k) * EVERY] for k in range(WINDOW)]
    return sum(before) / WINDOW, sum(last) / WINDOW


def choose_length(curve):
    """Rows for every candidate and the chosen L (5,000,000 if no candidate is flat)."""
    rows, chosen = [], None
    for length in CANDIDATES:
        before, last = window_means(curve, length)
        flat = before - last < FLAT_M
        rows.append({"L": length, "mean_before_m": round(before, 4), "mean_last_m": round(last, 4),
                     "drop_m": round(before - last, 4), "flat": int(flat)})
        if flat and chosen is None:
            chosen = length
    return rows, chosen or CANDIDATES[-1], chosen is not None


def figure(curve, length):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from trustmap.experiments import save_figure

    x = sorted(curve)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([d / 1e6 for d in x], [curve[d] for d in x], "-", color="#2a6fb0", linewidth=2)
    before, last = window_means(curve, length)
    for lo, hi, mean in ((length - 19 * EVERY, length - 10 * EVERY, before), (length - 9 * EVERY, length, last)):
        ax.hlines(mean, lo / 1e6, hi / 1e6, colors="#333333", linewidth=2)
    ax.axvline(length / 1e6, color="#888888", linestyle=":", linewidth=1)
    ax.annotate(f"L = {length / 1e6:g}M", (length / 1e6, 4.35), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color="#333333")
    ax.set_ylim(3.0, 4.5)
    ax.set_xlabel("decisions trained (millions)")
    ax.set_ylabel("validation regret (m)")
    ax.set_title("Pilot: PPO-NoPrior seed 0 (black bars: window means of the L rule)", fontsize=9)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save_figure(fig, "pilot_noprior")
    plt.close(fig)


def main():
    from trustmap.experiments import write_csv

    curve = load_curve()
    rows, length, flat = choose_length(curve)
    write_csv(OUT_DIR / "length_rule.csv", rows)
    write_csv(OUT_DIR / "validation_curve.csv", [{"decisions": d, "regret_m": round(curve[d], 4)} for d in sorted(curve)])
    figure(curve, length)
    for r in rows:
        print(r)
    print(f"L = {length:,}" + ("" if flat else " (no candidate flat: PPO-NoPrior still improving)"))


if __name__ == "__main__":
    main()

"""Gazebo result rows (Point 9e, "Cost of a decision") from the runner's per-episode files.

    python -m trustmap.gazebo_summary                 # reads results/gazebo/house_*.csv

Writes results/gazebo/summary.csv with one line per policy and row. Every
proportion comes with its raw count (_k of _n) and a Wilson 95% interval
(_lo, _hi), Q18b; the intervals cover episode-to-episode chance only, since
one policy seed runs in Gazebo.
  decision     success, SPL, decision regret (m), first-decision success and
               planned distance, all on planned (A*) distances, plus
               matches_2d: the share of episodes whose Gazebo decision metrics
               equal the 2D reference of the same episode (gazebo_reference.py;
               for episodes 1-25 of each house that reference is itself checked
               against the E1 records).

What the decision row is and is not. By the locked design ("Cost of a
decision"), the decision row is computed on planned distances with the shared
RoomSearch rules, so it re-plays the 2D trust result in Gazebo; the new
measurement in Gazebo is driving (end-to-end row). matches_2d is still a real
check: the Gazebo side uses the numpy export of the policy (policy_export.py)
on a house rebuilt from its seed, while the 2D reference uses the PyTorch
network on the saved pool house, so agreement shows that the export, the rebuilt house and
the episode list are the same as in 2D. The per-episode column same_as_2d
written by the runner compares the runner with a re-play of the same exported
policy, so it is true by construction and is not reported.
  end_to_end   driven distance, driving overhead (driven / planned - 1), Nav2
               failure rate (failed goals / goals; a goal fails after two
               attempts, Q11.4), end-to-end success (Q11.5) and the share of
               episodes where the virtual camera at the true pose agreed with
               the search rules.
Uses the standard library only, so it also runs under ROS's Python.
"""

import argparse
import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REFERENCE = REPO / "results" / "gazebo" / "reference_2d.csv"   # written by gazebo_reference.py (Q22)
COMPARED = (("success", "success"), ("spl", "spl"), ("regret_m", "regret_m"), ("planned_m", "distance_m"))
Z95 = 1.959964  # standard normal quantile for a 95% interval


def add_2d_match(rows):
    """Set row["matches_2d"] to 1 when the episode's decision metrics equal the 2D reference (within 1 mm)."""
    with open(REFERENCE, newline="") as fh:
        ref = {(r["policy"], int(r["house"]), int(r["episode"])): r for r in csv.DictReader(fh)}
    for r in rows:
        twin = ref.get((r["policy"], int(r["house"]), int(r["episode"])))
        if twin is None:
            r["matches_2d"] = float("nan")
            continue
        r["matches_2d"] = int(all(abs(float(r[g]) - float(twin[t])) < 1e-3 for g, t in COMPARED))


def wilson(k, n, z=Z95):
    """Wilson 95% interval for a proportion k / n (Q18b).

    In plain words: the plain "p plus or minus 1.96 standard errors" interval
    breaks down near 0 or 1 (with 95 successes out of 100 it can go above 1).
    The Wilson interval instead asks which true success rates would make the
    observed k / n unsurprising, which pulls the interval slightly toward 0.5
    and keeps it inside [0, 1]. It covers episode-to-episode chance only.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def proportion(prefix, k, n):
    """Columns <prefix>, <prefix>_k, <prefix>_n, <prefix>_lo, <prefix>_hi."""
    lo, hi = wilson(k, n)
    return {prefix: round(k / n, 4) if n else float("nan"), f"{prefix}_k": int(k), f"{prefix}_n": int(n),
            f"{prefix}_lo": round(lo, 4), f"{prefix}_hi": round(hi, 4)}


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def summarize(rows):
    out = []
    for policy in dict.fromkeys(r["policy"] for r in rows):
        eps = [r for r in rows if r["policy"] == policy]
        f = lambda k: [float(r[k]) for r in eps]  # noqa: E731
        goals = sum(f("decisions"))
        houses = " ".join(sorted({r["house"] for r in eps}))
        n = len(eps)
        out.append({"policy": policy, "row": "decision", "houses": houses, "episodes": n,
                    **proportion("success", sum(f("success")), n),
                    "spl": round(mean(f("spl")), 4),
                    "regret_m": round(mean(f("regret_m")), 4),
                    **proportion("success_first_decision", sum(f("success_first_decision")), n),
                    "planned_m": round(mean(f("planned_m")), 3),
                    **proportion("matches_2d", sum(f("matches_2d")), n)})
        planned, driven = sum(f("planned_m")), sum(f("driven_m"))
        out.append({"policy": policy, "row": "end_to_end", "houses": houses, "episodes": len(eps),
                    "driven_m": round(mean(f("driven_m")), 3),
                    "overhead_total": round(driven / planned - 1, 4) if planned else 0.0,
                    "overhead_mean": round(mean(f("overhead")), 4),
                    **proportion("nav_failure_rate", sum(f("nav_failures")), goals),  # failed goals / goals
                    "episodes_with_nav_failure": int(sum(1 for x in f("nav_failures") if x > 0)),
                    **proportion("end_to_end_success", sum(f("end_to_end_success")), n),
                    **proportion("camera_agrees", sum(f("camera_agrees")), n)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=str(REPO / "results" / "gazebo"))
    a = p.parse_args()
    d = Path(a.dir)
    rows = []
    for path in sorted(d.glob("house_*.csv")):
        with open(path, newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"no house_*.csv in {d}")
    add_2d_match(rows)
    summary = summarize(rows)
    fields = list(dict.fromkeys(k for r in summary for k in r))
    with open(d / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r)
    print(f"wrote {d / 'summary.csv'}")


if __name__ == "__main__":
    main()

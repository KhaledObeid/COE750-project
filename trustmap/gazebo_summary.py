"""Gazebo result rows (Point 9e, "Cost of a decision") from the runner's per-episode files.

    python -m trustmap.gazebo_summary                 # reads results/gazebo/house_*.csv

Writes results/gazebo/summary.csv with one line per policy and row:
  decision     success, SPL, decision regret (m), first-decision success and
               planned distance, all on planned (A*) distances, plus
               matches_e1: the share of episodes whose Gazebo decision metrics
               equal the stored 2D E1 records of the same episode (9e).

What the decision row is and is not. By the locked design ("Cost of a
decision"), the decision row is computed on planned distances with the shared
RoomSearch rules, so it re-plays the 2D trust result in Gazebo; the new
measurement in Gazebo is driving (end-to-end row). matches_e1 is still a real
check: the Gazebo side uses the numpy export of the policy (policy_export.py)
on a house rebuilt from its seed, while E1 used the PyTorch network on the
saved pool house, so agreement shows that the export, the rebuilt house and
the episode list are the same as in 2D. The per-episode column same_as_2d
written by the runner compares the runner with a re-play of the same exported
policy, so it is true by construction and is not reported.
  end_to_end   driven distance, driving overhead (driven / planned - 1), Nav2
               failure rate (failed goals / goals; a goal fails after two
               attempts, Q11.4), end-to-end success (Q11.5) and the share of
               episodes where the virtual camera at the true pose agreed with
               the search rules.
Uses csv and numpy only, so it also runs under ROS's Python.
"""

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
E1_RECORDS = REPO / "results" / "e1" / "main_rho0.4.npz"   # 9e: rho = 0.4, the E1 test set (9b)
GAZEBO_POLICY = REPO / "gazebo" / "policies" / "ppo_conf.npz"
FIRST_TEST_HOUSE = 200_000                                  # 3a: test seeds start here
EPISODES_PER_TEST_HOUSE = 25                                # 9b
COMPARED = ("success", "spl", "regret_m")


def e1_key(policy):
    """Key prefix of a Gazebo policy in the E1 records, or None if it has none."""
    import numpy as np

    if policy == "Greedy map follower":
        return "follower/None"
    if policy == "ppo_conf":
        source = str(np.load(GAZEBO_POLICY, allow_pickle=True)["source"])  # .../conf_..._seed4/best_model.zip
        return "ppo_conf/" + source.split("_seed")[-1].split("/")[0]
    return None


def add_e1_match(rows):
    """Set row["matches_e1"] to 1 when the episode's decision metrics equal the E1 record (within 1 mm)."""
    import numpy as np

    records = np.load(E1_RECORDS)
    for r in rows:
        key = e1_key(r["policy"])
        i = (int(r["house"]) - FIRST_TEST_HOUSE) * EPISODES_PER_TEST_HOUSE + int(r["episode"])
        if key is None or records["episode/house_seed"][i] != int(r["house"]):
            r["matches_e1"] = float("nan")
            continue
        same = all(abs(float(r[f]) - float(records[f"{key}/{f}"][i])) < 1e-3 for f in COMPARED)
        same = same and abs(float(r["planned_m"]) - float(records[f"{key}/distance_m"][i])) < 1e-3
        r["matches_e1"] = int(same)


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def summarize(rows):
    out = []
    for policy in dict.fromkeys(r["policy"] for r in rows):
        eps = [r for r in rows if r["policy"] == policy]
        f = lambda k: [float(r[k]) for r in eps]  # noqa: E731
        goals = sum(f("decisions"))
        houses = " ".join(sorted({r["house"] for r in eps}))
        out.append({"policy": policy, "row": "decision", "houses": houses, "episodes": len(eps),
                    "success": round(mean(f("success")), 4), "spl": round(mean(f("spl")), 4),
                    "regret_m": round(mean(f("regret_m")), 4),
                    "success_first_decision": round(mean(f("success_first_decision")), 4),
                    "planned_m": round(mean(f("planned_m")), 3),
                    "matches_e1": round(mean(f("matches_e1")), 4)})
        planned, driven = sum(f("planned_m")), sum(f("driven_m"))
        out.append({"policy": policy, "row": "end_to_end", "houses": houses, "episodes": len(eps),
                    "driven_m": round(mean(f("driven_m")), 3),
                    "overhead_total": round(driven / planned - 1, 4) if planned else 0.0,
                    "overhead_mean": round(mean(f("overhead")), 4),
                    "nav_failure_rate": round(sum(f("nav_failures")) / goals, 4) if goals else 0.0,
                    "episodes_with_nav_failure": int(sum(1 for x in f("nav_failures") if x > 0)),
                    "end_to_end_success": round(mean(f("end_to_end_success")), 4),
                    "camera_agrees": round(mean(f("camera_agrees")), 4)})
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
    add_e1_match(rows)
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

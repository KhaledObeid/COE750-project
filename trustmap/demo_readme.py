"""Write results/demo/README.md from the recorded demo episodes (demo only).

    python -m trustmap.demo_readme

Reads results/demo/selection.json (trustmap.demo_select) and every
results/demo/<house>_<episode>/episode.json (trustmap.gazebo_demo), and writes
the README with the selection rule, one table row per episode and the 2D GIF
episode, so the README always describes the episodes actually recorded.
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEMO = REPO / "results" / "demo"


def label(d, room):
    return d["room_labels"][room]


def row(d):
    s, h = d["shown_to_robot"], d["hidden_from_robot"]
    folder = f"{d['house']}_{d['episode']}"
    rooms = " → ".join(label(d, x["room"]) for x in d["decisions"])
    saw = any(x.get("camera_saw_target") for x in d["decisions"])
    files = [f"[video]({folder}/video.mp4)"] + ([f"[still]({folder}/still.png)"] if d.get("still") else []) \
        + [f"[json]({folder}/episode.json)"]
    outcome = "success" if d["success"] else "**failure**"
    return (f"| {d['house']} | {d['episode']} | {s['target'].replace('_', ' ')} | {d['rho']:g} | "
            f"{s['c']:.2f} ({'correct' if h['claim_correct'] else 'wrong'}) | {label(d, h['object_room'])} | "
            f"{rooms} | {outcome} | {d['planned_m']:.1f} / {d['driven_m']:.1f} | {d['regret_m']:.2f} | "
            f"{'yes' if saw else 'no'} | {', '.join(files)} |")


def main():
    sel = json.loads((DEMO / "selection.json").read_text())
    eps = []
    for e in sel["episodes"]:
        path = DEMO / f"{e['house']}_{e['episode']}" / "episode.json"
        if path.exists():
            eps.append(json.loads(path.read_text()))
        else:
            print(f"  not recorded yet: {path.parent.name}")
    n_succ = sum(d["success"] for d in eps)
    targets = sorted({d["shown_to_robot"]["target"].replace("_", " ") for d in eps})
    gif = sel.get("gif_episode")
    lines = [
        "# Demo episodes (Gazebo, PPO-Conf)",
        "",
        "**These are hand-picked illustrative examples. They are not part of the Gazebo result rows** (those come "
        "only from `trustmap.gazebo_runner`, see `results/gazebo/summary.csv`). They follow the DECISIONS paragraph "
        "\"Demo material (Khaled, 2026-11-19; refines 9e and 11b)\" and Q18b (re-recorded with the retrained "
        "policy). This file is written by `python -m trustmap.demo_readme`.",
        "",
        "## How the episodes were picked",
        "",
        "The candidates are the 25 E1 test episodes (9b, seed 200,000) of each demo house, 200,000, 200,001, "
        "200,002 and 200,003, at ρ = 0.4 and κ = 1: "
        f"{sel['candidates_at_rho_0.4']} candidates. Each one was played in 2D by the exported PPO-Conf policy "
        "(`gazebo/policies/ppo_conf.npz`, the median-validation seed); Gazebo decisions are identical to 2D, so the "
        "2D outcome is the Gazebo decision outcome. The rule (`python -m trustmap.demo_select`, written to "
        "`selection.json`) is:",
        "",
        "- successes: go through the houses in order; in each house take the first 2 successful episodes (by episode "
        "index) whose target has not already been selected, falling back to any target if none is left;",
        "- failures: take the first 2 failed episodes in scan order (house order, then episode index) at ρ = 0.4, "
        "falling back to ρ = 0.6 and then 0.8 if there are fewer than 2.",
        "",
        f"{sel['failures_at_rho_0.4']} of the {sel['candidates_at_rho_0.4']} candidates fail at ρ = 0.4. The result "
        f"is {len(eps)} episodes: {n_succ} successes and {len(eps) - n_succ} failures, targets: {', '.join(targets)}.",
        "",
        "## Episodes",
        "",
        "| house | episode | target | ρ | claim c (claim) | object room | rooms searched | outcome | "
        "planned / driven (m) | regret (m) | camera saw object | files |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *[row(d) for d in eps],
        "",
        "\"Camera saw object\" is the virtual camera (field-of-view cone plus line of sight) at the robot's actual "
        "pose after its 360-degree look. Objects are placed within 1.4 m of the viewpoint and the camera sees "
        "1.5 m, so a robot stopped within Nav2's 0.10 m goal tolerance still sees the object (Q18c).",
        "",
        "## What each file shows",
        "",
        "`video.mp4` (1280 × 720, H.264, 3× simulation speed) shows the fixed overhead camera on the left. The room "
        "labels are drawn on top, the claimed room is marked \"map: here, c = …\", and a red ring marks the object. "
        "On the right is a panel synchronised to the simulation timestamps:",
        "",
        "- what the robot is told at the start: target, start room, claimed room and confidence c, ρ, κ, and each "
        "room's habit weight for the target;",
        "- a box \"hidden from the robot\": the true reliability r, the object's real room, and whether the claim is "
        "correct;",
        "- one line per decision as it happens: the chosen room, the optimum's choice in the same state, that "
        "choice's regret in meters, then the outcome (FOUND, not here, or FAILURE after the third search);",
        "- at the end, planned and driven distance and the episode's regret.",
        "",
        "`still.png` (successes only) is one picture from the robot's camera (`/camera/image`) after the robot "
        "detected the object and turned toward it. `episode.json` holds everything the panel uses. `logs/` holds "
        "the Gazebo launch and runner logs.",
        "",
        "## 2D animation",
        "",
    ]
    if gif:
        lines.append(
            f"`demo_2d.gif` and `demo_2d_follower.gif` are the 2D backup animation of test house {gif['house']:,} "
            f"episode {gif['episode']} at ρ = {gif['rho']:g} ({gif['target'].replace('_', ' ')}), chosen by the rule "
            "in `trustmap/demo_select.py` (first episode of house 200,000 where PPO-Conf finds the object, the "
            "greedy map follower fails, and PPO-Conf drives less). PPO-Conf finds the object "
            f"({gif['ppo_conf_planned_m']:.1f} m), while the greedy map follower fails "
            f"({gif['follower_planned_m']:.1f} m).")
    (DEMO / "README.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {DEMO / 'README.md'} ({len(eps)} episodes)")


if __name__ == "__main__":
    main()

"""Submission media: a few 2D clips that show each main result, and the media folder.

    python -m trustmap.media                       # every clip, then submission/media/
    python -m trustmap.media --clips variants trust
    python -m trustmap.media --folder-only         # only rebuild submission/media/

Each clip plays ONE test episode side by side with several policies, so the
only thing that differs between the panels is the policy. Every panel shows
the house, the map's claim and its displayed confidence c, the target (red
star, hidden from the robot), the robot driving the planned A* path, the rooms
already searched (grey), and one log line per decision: the room chosen, the
optimum's choice in the same state, and that decision's regret in meters
(Point 8b). The header gives what the robot is told and, separately, what is
hidden from it (the true reliability r and the object's room).

The episodes are illustrations, not results. They come from the test set
(9b: 25 episodes per test house, seed 200,000) and each is picked by a fixed
rule written below, applied in a fixed scan order (test houses in pool order,
then episode index), so the choice is not a hand search for a flattering case:

  variants     E1 / H1. Test kappa 1, rho = 0.6. PPO-NoPrior, PPO-Binary,
               PPO-Conf and the greedy map follower. First episode where
               PPO-Conf has regret below 0.01 m and succeeds, the follower
               fails, and PPO-NoPrior and PPO-Binary both have regret above
               0.5 m.
  trust        E2 / H2. Test kappa 1, rho 0.2-0.8 pooled. PPO-Conf on two
               episodes of the same house with the same start room and the
               same claimed room: a low-confidence one (c < 0.45) where the
               optimum does not search the claimed room first, and a high-
               confidence one (c > 0.7) where it does, PPO-Conf agreeing with
               the optimum's first room in both and finding the object in both
               (so the clip is not about luck). First house with such a pair
               (scan: house, then rho ascending, then episode index).
  overconfident, underconfident
               E3 / H3 (Q24). Test kappa 3 (overconfident map) or kappa 0.5
               (underconfident map), rho = 0.6. PPO-Conf trained at kappa 0.5,
               1 and 3. First episode where the policy trained at the test
               kappa has regret below 0.01 m and succeeds, and both other
               policies have regret above 0.5 m.

PPO policies are the median-validation seed of each run group (as for
Gazebo, 9e), with greedy actions. Clips are written as MP4 and GIF to
results/media/, with clips.json recording each chosen episode and outcome.
Then submission/media/ is assembled from these clips, the result figures and
the recorded Gazebo demo (see FOLDER below) with a README index.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from trustmap.baselines import GreedyMapFollower  # noqa: E402
from trustmap.episode import DEFAULT_MAX_DECISIONS  # noqa: E402
from trustmap.evaluation import make_test_episodes, play  # noqa: E402
from trustmap.experiments import Condition  # noqa: E402
from trustmap.gazebo_demo import room_labels  # noqa: E402
from trustmap.generator import CONNECTIVITY, generate_house, place_object  # noqa: E402
from trustmap.optimum import solve_episode  # noqa: E402
from trustmap.planning import astar  # noqa: E402
from trustmap.search import RoomSearch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLIP_DIR = REPO / "results" / "media"
FOLDER = REPO / "submission" / "media"
TEST_SEED = 200_000
PER_HOUSE = 25
STEP_M = 0.25      # robot moves this far per animation frame
FPS = 12
CALIBRATION_NAMES = {0.5: "underconfident", 1.0: "honest", 3.0: "overconfident"}


# ---------------------------------------------------------------- policies

def ppo_policy(variant_key, kappa=1.0, show_kappa=False):
    """Greedy MaskablePPO policy of the median-validation seed (9e)."""
    from sb3_contrib import MaskablePPO

    from trustmap.observation import VARIANT_KEYS
    from trustmap.policy_export import median_validation_run
    from trustmap.ppo import PPOPolicy

    run = median_validation_run(variant_key, kappa=kappa)
    names = {"conf": "PPO-Conf", "binary": "PPO-Binary", "noprior": "PPO-NoPrior"}
    name = names[variant_key] + (f" (trained kappa {kappa:g})" if show_kappa or kappa != 1.0 else "")
    policy = PPOPolicy(MaskablePPO.load(run / "best_model.zip", device="cpu"), VARIANT_KEYS[variant_key], name=name)
    policy.run = run.name
    return policy


def follower():
    p = GreedyMapFollower()
    p.name, p.run = "Greedy map follower", None
    return p


# ---------------------------------------------------------------- episodes

def test_episodes(rho, kappa):
    """The E1/E3 test episodes (9b) at one rho and kappa, as (house, episode, index in house)."""
    from trustmap.pool import load_pool

    houses = load_pool("test")
    eps = make_test_episodes(houses, Condition("media", kappa=kappa).config(rho), PER_HOUSE, TEST_SEED)
    return [(house, ep, i % PER_HOUSE) for i, (house, ep) in enumerate(eps)]


def regret_m(search, solution):
    """Per-decision regret in meters (8b), in the order the decisions were made."""
    out = []
    for current, bits, chosen in search.history:
        q = solution.q_values(current, bits)
        out.append(float(q.max() - q[chosen]) * search.house.max_distance)
    return out


def outcome(policy, house, ep):
    search = play(policy, house, ep, DEFAULT_MAX_DECISIONS, np.random.default_rng(0))
    solution = solve_episode(house, ep, DEFAULT_MAX_DECISIONS)
    return search, sum(regret_m(search, solution))


def first_room(policy, house, ep):
    search = RoomSearch(house, ep, DEFAULT_MAX_DECISIONS)
    return int(ep.row_order[policy.choose(search, np.random.default_rng(0))])


# ---------------------------------------------------------------- selection rules (module docstring)

def pick_variants():
    pols = [ppo_policy("noprior"), ppo_policy("binary"), ppo_policy("conf"), follower()]
    for house, ep, i in test_episodes(0.6, 1.0):
        conf_s, conf_r = outcome(pols[2], house, ep)
        if not conf_s.success or conf_r >= 0.01:
            continue
        if outcome(pols[3], house, ep)[0].success:
            continue
        if all(outcome(p, house, ep)[1] > 0.5 for p in pols[:2]):
            return dict(clip="variants", rho=0.6, kappa=1.0, items=[(house, ep, i)], policies=pols,
                        title="Same episode, four agents (main comparison E1, H1)")
    raise RuntimeError("no episode meets the variants rule")


def pick_trust():
    conf = ppo_policy("conf")
    by_house = {}
    for rho in (0.2, 0.4, 0.6, 0.8):
        for house, ep, i in test_episodes(rho, 1.0):
            by_house.setdefault(house.seed, []).append((rho, house, ep, i))
    for seed in sorted(by_house, key=lambda s: s):
        items = by_house[seed]
        for rho_lo, house, lo, i_lo in items:
            if lo.c >= 0.45:
                continue
            opt_lo = solve_episode(house, lo, DEFAULT_MAX_DECISIONS).best_room(lo.start_room, 1 << lo.start_room)
            if opt_lo == lo.claimed_room or first_room(conf, house, lo) != opt_lo:
                continue
            if not outcome(conf, house, lo)[0].success:
                continue
            for rho_hi, _, hi, i_hi in items:
                if hi.c <= 0.7 or (hi.start_room, hi.claimed_room) != (lo.start_room, lo.claimed_room):
                    continue
                sol = solve_episode(house, hi, DEFAULT_MAX_DECISIONS)
                if sol.best_room(hi.start_room, 1 << hi.start_room) != hi.claimed_room:
                    continue
                if first_room(conf, house, hi) == hi.claimed_room and outcome(conf, house, hi)[0].success:
                    return dict(clip="trust", rho=[rho_lo, rho_hi], kappa=1.0,
                                items=[(house, lo, i_lo), (house, hi, i_hi)], policies=[conf, conf],
                                title="PPO-Conf, same house, same claimed room: low against high confidence "
                                      "(trust threshold E2, H2)")
    raise RuntimeError("no pair meets the trust rule")


def pick_calibration(test_kappa):
    pols = [ppo_policy("conf", k, show_kappa=True) for k in (0.5, 1.0, 3.0)]
    matched = (0.5, 1.0, 3.0).index(test_kappa)
    for house, ep, i in test_episodes(0.6, test_kappa):
        s, r = outcome(pols[matched], house, ep)
        if not s.success or r >= 0.01:
            continue
        if all(outcome(p, house, ep)[1] > 0.5 for k, p in enumerate(pols) if k != matched):
            name = CALIBRATION_NAMES[test_kappa]
            return dict(clip=name, rho=0.6, kappa=test_kappa, items=[(house, ep, i)], policies=pols,
                        title=f"Same episode on an {name} map (kappa = {test_kappa:g}), PPO-Conf trained at three "
                              f"calibrations (calibration study E3, H3)")
    raise RuntimeError(f"no episode meets the calibration rule at kappa {test_kappa}")


# ---------------------------------------------------------------- animation

def panel_frames(layout, house, ep, policy, labels):
    """Frames of one panel: (robot xy, searched flags, trail points, log lines, finished)."""
    search = RoomSearch(house, ep, DEFAULT_MAX_DECISIONS)
    solution = solve_episode(house, ep, DEFAULT_MAX_DECISIONS)
    rng = np.random.default_rng(0)
    xy = layout.viewpoint_xy(ep.start_room)
    trail, log = [xy], [f"start in the {labels[ep.start_room]} (searched)"]
    frames = [(xy, search.searched.copy(), list(trail), list(log), False)] * 10
    while not search.done:
        before, bits = search.current_room, search.searched_bits
        row = policy.choose(search, rng)
        room = int(ep.row_order[row])
        q = solution.q_values(before, bits)
        best = int(np.argmax(q))
        regret = float(q.max() - q[room]) * house.max_distance
        _, path = astar(layout.planning_grid, layout.viewpoints[before], layout.viewpoints[room], CONNECTIVITY)
        pts = np.array([layout.grid.cell_to_world(c) for c in path])
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        line = f"{search.decisions + 1}. {labels[room]}"
        for d in np.arange(0, seg[-1], STEP_M):
            p = (float(np.interp(d, seg, pts[:, 0])), float(np.interp(d, seg, pts[:, 1])))
            trail.append(p)
            frames.append((p, search.searched.copy(), list(trail), log + [line + " ..."], False))
        trail.append(tuple(pts[-1]))
        search.step(row)
        result = "FOUND" if search.success else ("not here, FAILED (3 searches used)" if search.done else "not here")
        opt = "same as the optimum" if room == best else f"optimum: {labels[best]}"
        log.append(f"{line}: {result}\n     regret {regret:.1f} m, {opt}")
        frames += [(tuple(pts[-1]), search.searched.copy(), list(trail), list(log), False)] * 10
    total = sum(regret_m(search, solution))
    log.append(f"{'success' if search.success else 'failure'}, {search.distance_m:.1f} m driven, "
               f"regret {total:.1f} m")
    frames.append((trail[-1], search.searched.copy(), list(trail), list(log), True))
    return frames, search, total


def animate(pick):
    """Write <clip>.mp4 and <clip>.gif and return the clip's record for clips.json."""
    panels = []
    items = pick["items"] * len(pick["policies"]) if len(pick["items"]) == 1 else pick["items"]
    for (house, ep, i), policy in zip(items, pick["policies"]):
        layout = generate_house(house.seed)
        labels = room_labels([room.type for room in layout.rooms])
        target = place_object(layout, ep.object_room, np.random.default_rng([house.seed, i]))
        frames, search, total = panel_frames(layout, house, ep, policy, labels)
        panels.append(dict(layout=layout, labels=labels, ep=ep, house=house, index=i, target=target,
                           frames=frames, policy=policy, search=search, regret=total))
    n = max(len(p["frames"]) for p in panels) + 2 * FPS  # hold the last frame for 2 s

    width = 5.6 if len(panels) == 2 else 4.4  # two panels get more room for their own headers
    fig, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), 6.4), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.25, wspace=0.05)
    rhos = pick["rho"] if isinstance(pick["rho"], list) else [pick["rho"]] * len(panels)
    fig.suptitle(pick["title"], fontsize=11, fontweight="bold", y=0.98)
    if len(pick["items"]) == 1:  # one episode for every panel: one shared header
        p0 = panels[0]
        fig.text(0.5, 0.925, _told(p0, rhos[0], pick["kappa"]), ha="center", fontsize=9)
        fig.text(0.5, 0.885, _hidden(p0), ha="center", fontsize=9, color="tab:red")
    artists = []
    for k, (ax, p) in enumerate(zip(axes[0], panels)):
        artists.append(_draw_panel(ax, p))
        if pick["clip"] == "trust":  # two different episodes: each panel gets its own header
            ax.set_title(f"{p['policy'].name}, map confidence c = {p['ep'].c:.2f}\n"
                         + _told(p, rhos[k], pick["kappa"], short=True) + "\n" + _hidden(p, short=True),
                         fontsize=8.5)
        else:
            ax.set_title(p["policy"].name, fontsize=10, fontweight="bold")

    def draw(t):
        out = []
        for p, a in zip(panels, artists):
            xy, searched, trail, log, _ = p["frames"][min(t, len(p["frames"]) - 1)]
            a["robot"].set_data([xy[0]], [xy[1]])
            a["trail"].set_data([q[0] for q in trail], [q[1] for q in trail])
            for s, shade in zip(searched, a["shades"]):
                shade.set_alpha(0.35 if s else 0.0)
            a["log"].set_text("\n".join(log))
            out += [a["robot"], a["trail"], a["log"], *a["shades"]]
        return out

    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, draw, frames=n, interval=1000 / FPS, blit=False)
    stem = CLIP_DIR / pick["clip"]
    anim.save(f"{stem}.mp4", writer=FFMpegWriter(fps=FPS, bitrate=1800), dpi=100)
    anim.save(f"{stem}.gif", writer=PillowWriter(fps=FPS), dpi=60)
    draw(n - 1)
    fig.savefig(f"{stem}_last_frame.png", dpi=110)
    plt.close(fig)
    print(f"  wrote {stem.relative_to(REPO)}.mp4/.gif/_last_frame.png")
    return dict(
        clip=pick["clip"], title=pick["title"], kappa=pick["kappa"],
        panels=[dict(policy=p["policy"].name, run=p["policy"].run, house=p["house"].seed, episode=p["index"],
                     rho=rhos[k], target=p["ep"].target, c=round(p["ep"].c, 3), r=round(p["ep"].r, 3),
                     claimed_room=p["labels"][p["ep"].claimed_room], object_room=p["labels"][p["ep"].object_room],
                     rooms_searched=[p["labels"][h[2]] for h in p["search"].history],
                     success=bool(p["search"].success), planned_m=round(p["search"].distance_m, 2),
                     regret_m=round(p["regret"], 3)) for k, p in enumerate(panels)])


def _told(p, rho, kappa, short=False):
    ep, lab = p["ep"], p["labels"]
    if short:
        return (f"house {p['house'].seed}, episode {p['index']}, rho = {rho:g}\nfind the "
                f"{ep.target.replace('_', ' ')}, start in the {lab[ep.start_room]}")
    return (f"told to the robot: find the {ep.target.replace('_', ' ')}, start in the {lab[ep.start_room]}, "
            f"map says {lab[ep.claimed_room]} with c = {ep.c:.2f}"
            f"   (test house {p['house'].seed}, episode {p['index']}, rho = {rho:g}, kappa = {kappa:g})")


def _hidden(p, short=False):
    ep, lab = p["ep"], p["labels"]
    if short:
        return f"hidden: r = {ep.r:.2f}, object in the {lab[ep.object_room]}"
    return (f"hidden from the robot: true reliability r = {ep.r:.2f}, object is in the {lab[ep.object_room]} "
            f"(claim {'correct' if ep.claim_correct else 'wrong'})")


def _draw_panel(ax, p):
    layout, ep, labels = p["layout"], p["ep"], p["labels"]
    g = layout.grid
    rows, cols = g.shape
    extent = (g.origin[0], g.origin[0] + cols * g.cell_size, g.origin[1], g.origin[1] + rows * g.cell_size)
    ax.imshow(np.where(g.occupied, 1, 0), origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1)
    shades = []
    for k, room in enumerate(layout.rooms):
        x0, y0, x1, y1 = (v * g.cell_size for v in room.rect)
        if k == ep.claimed_room:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="tab:blue", lw=2.5))
        shade = Rectangle((x0, y0), x1 - x0, y1 - y0, color="grey", alpha=0.0)
        ax.add_patch(shade)
        shades.append(shade)
        label = labels[k] + (f"\nmap: here, c = {ep.c:.2f}" if k == ep.claimed_room else "")
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.5, label, ha="center", fontsize=7,
                color="tab:blue" if k == ep.claimed_room else "black",
                fontweight="bold" if k == ep.claimed_room else "normal")
    ax.plot(*p["target"], "*", color="tab:red", markersize=13)
    trail, = ax.plot([], [], "-", color="tab:green", lw=1.5, alpha=0.7)
    robot, = ax.plot([], [], "o", color="tab:green", markersize=11, markeredgecolor="black")
    ax.set_xticks([])
    ax.set_yticks([])
    log = ax.text(0.0, -0.03, "", transform=ax.transAxes, fontsize=8, va="top", ha="left", family="monospace")
    return dict(shades=shades, trail=trail, robot=robot, log=log)


# ---------------------------------------------------------------- submission folder

# (file in the repository, name in submission/media/, one-line description for the README)
FIGURES = [
    ("results/figures/fig_search.png", "01_world_house_and_search_episode.png",
     "A generated test house (occupancy grid, rooms, viewpoints) and one search episode."),
    ("results/figures/fig_map.png", "02_world_map_error_model.png",
     "How the map is made wrong: true reliability r per corruption level rho, and displayed confidence c "
     "against r for honest and miscalibrated maps."),
    ("results/figures/fig_observation.png", "03_agent_observation_and_variant_masks.png",
     "The 5 x 6 observation and what PPO-Conf, PPO-Binary and PPO-NoPrior are allowed to see."),
    ("results/figures/pilot_noprior.png", "04_training_length_pilot.png",
     "Pilot run used to fix the training length at 3M decisions."),
    ("results/figures/learning_curves.png", "05_training_learning_curves.png",
     "Validation regret during training for every PPO run."),
    ("results/figures/e0_qlearning.png", "06_e0_qlearning_reaches_optimum.png",
     "E0: tabular Q-learning converges to the value-iteration optimum."),
    ("results/figures/e1_regret.png", "07_e1_regret_vs_corruption.png",
     "E1 (H1): regret against corruption level for every agent and baseline."),
    ("results/figures/e2_trust.png", "09_e2_follow_rate_vs_threshold.png",
     "E2 (H2): how often each agent searches the claimed room first, against c minus c*."),
    ("results/figures/e3_calibration.png", "11_e3_calibration_3x3.png",
     "E3 (H3): PPO-Conf trained at kappa 0.5, 1 and 3, each tested at 0.5, 1 and 3, with the Bayes planners."),
    ("results/figures/h4_habit_gap.png", "14_h4_map_value_by_habit.png",
     "H4: value of the map for strong- and weak-habit targets."),
    ("results/figures/procthor_regret.png", "15_procthor_unseen_houses_regret.png",
     "ProcTHOR-10K houses from another generator, never trained on: regret against rho."),
    ("results/procthor/houses.png", "16_procthor_houses.png", "The converted ProcTHOR-10K test houses."),
    ("results/figures/fig_gazebo.png", "17_gazebo_world_and_robot.png",
     "Gazebo Fortress world exported from a test house, the robot and its camera view."),
    ("results/figures/fig_demo.png", "18_gazebo_episode_screenshot.png",
     "Last frame of a Gazebo demo episode with the decision panel and the driven trail."),
]
CLIPS = [
    ("variants", "08_e1_same_episode_four_agents",
     "E1 (H1): one test episode (rho = 0.6) played by PPO-NoPrior, PPO-Binary, PPO-Conf and the greedy map "
     "follower."),
    ("trust", "10_e2_low_vs_high_confidence",
     "E2 (H2): PPO-Conf in the same house and with the same claimed room, once with a low and once with a high "
     "confidence: it skips the claim at low c and goes straight to it at high c, as the optimum does."),
    ("overconfident", "12_e3_overconfident_map",
     "E3 (H3): one episode on an overconfident map (kappa = 3) played by PPO-Conf trained at kappa 0.5, 1 and 3."),
    ("underconfident", "13_e3_underconfident_map",
     "E3 (H3): one episode on an underconfident map (kappa = 0.5) played by PPO-Conf trained at kappa 0.5, 1 "
     "and 3."),
]
# Gazebo demo episodes (results/demo, hand-picked by the rule in results/demo/README.md).
GAZEBO = [
    ("200001_1", "19_gazebo_confident_claim_followed",
     "Confident claim (c = 0.75, correct) followed straight away; the remote is found in the second bedroom."),
    ("200002_1", "20_gazebo_low_confidence_habit_first",
     "Low-confidence claim (c = 0.38) on the bedroom: the robot first checks the kitchen, where mugs usually are, "
     "then the living room, and finds the mug in the bedroom; every choice equals the optimum's (zero regret)."),
    ("200000_11", "21_gazebo_failure_without_regret",
     "Failure with zero regret: every choice was optimal, but the book was in the room left for last."),
]


def build_folder(clips_record):
    """Assemble submission/media/ (copies only) and write its README."""
    if FOLDER.exists():
        shutil.rmtree(FOLDER)
    FOLDER.mkdir(parents=True)
    lines = ["# Submission media", "",
             "Pictures and videos that show each part of the project: the world, training, every experiment "
             "(E0-E3, H4, ProcTHOR-10K) and the Gazebo runs. Built by `python -m trustmap.media` from files in "
             "`results/`; nothing here is a new result. The 2D clips and the Gazebo episodes are illustrations "
             "chosen by fixed rules (module docstring of `trustmap/media.py`, `results/demo/README.md`), not "
             "result rows. In every clip the red star is the object (hidden from the robot), the blue frame is "
             "the room the map claims, grey rooms are searched, and each decision line gives that decision's "
             "regret in meters against the exact optimum.", "",
             "| file | what it shows |", "|---|---|"]
    entries = []
    for src, dst, text in FIGURES:
        if (REPO / src).exists():
            entries.append((dst, text, [(REPO / src, dst)]))
    for clip, dst, text in CLIPS:
        rec = clips_record.get(clip)
        if rec is None or not (CLIP_DIR / f"{clip}.mp4").exists():
            continue
        detail = "; ".join(f"{p['policy']}: {'success' if p['success'] else 'failure'}, regret {p['regret_m']:.1f} m"
                           for p in rec["panels"])
        files = [(CLIP_DIR / f"{clip}.mp4", f"{dst}.mp4"), (CLIP_DIR / f"{clip}.gif", f"{dst}.gif"),
                 (CLIP_DIR / f"{clip}_last_frame.png", f"{dst}.png")]
        entries.append((f"{dst}.mp4 / .gif / .png", f"{text} Outcome: {detail}.", files))
    for ep, dst, text in GAZEBO:
        d = REPO / "results" / "demo" / ep
        files = [(d / "video.mp4", f"{dst}.mp4")]
        names = f"{dst}.mp4"
        if (d / "still.png").exists():
            files.append((d / "still.png", f"{dst}_robot_camera.png"))
            names += " / _robot_camera.png"
        entries.append((names, f"Gazebo demo, house {ep.replace('_', ', episode ')}, rho = 0.4: {text}", files))
    for name, text, files in sorted(entries, key=lambda e: e[0]):
        for src, dst in files:
            shutil.copy2(src, FOLDER / dst)
        lines.append(f"| `{name}` | {text} |")
    lines += ["", "Gazebo videos: overhead camera on the left (3x simulation speed), decision panel on the right; "
              "robot-camera stills are taken after the virtual camera detected the object.", ""]
    (FOLDER / "README.md").write_text("\n".join(lines))
    print(f"  wrote {FOLDER.relative_to(REPO)}/ ({len(list(FOLDER.iterdir())) - 1} files and README.md)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", nargs="*", default=["variants", "trust", "overconfident", "underconfident"],
                   choices=["variants", "trust", "overconfident", "underconfident"])
    p.add_argument("--folder-only", action="store_true")
    a = p.parse_args()
    record_path = CLIP_DIR / "clips.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    if not a.folder_only:
        pickers = {"variants": pick_variants, "trust": pick_trust,
                   "overconfident": lambda: pick_calibration(3.0), "underconfident": lambda: pick_calibration(0.5)}
        for clip in a.clips:
            print(f"{clip}: picking the episode")
            record[clip] = animate(pickers[clip]())
            CLIP_DIR.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record, indent=2))
    build_folder(record)


if __name__ == "__main__":
    main()

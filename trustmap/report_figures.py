"""Illustration figures for the report (Point 11a): what a house, an episode, the
observation, the map's error model and the Gazebo run look like.

    python -m trustmap.report_figures            # all five
    python -m trustmap.report_figures search     # one of: search observation map demo gazebo

Writes PDF (for LaTeX) and PNG (preview) into results/figures/:

  fig_search       test house 200,000 (grid, viewpoints, object cells, A* paths)
                   and one episode played by PPO-Conf and by the greedy map
                   follower: the 2D GIF episode chosen by the Q23 rule
                   (episode 16, rho = 0.4)
  fig_observation  the 5 x 6 observation at the start of that same episode,
                   and which columns each PPO variant sees
  fig_map          how the map is made wrong: the distribution of the true
                   reliability r for each rho, and the displayed confidence c
                   against r for kappa = 0.5, 1 and 3 (the values E3 uses, Q24)
  fig_demo         the last frame of one hand-picked Gazebo demo video (house
                   200,002, episode 1): overhead view and the decision panel,
                   with the robot's driven trail drawn in from all frames.
                   Needs ffmpeg, because it reads results/demo/.../video.mp4.
  fig_gazebo       the house rendered in Gazebo, a labelled close view of the
                   robot, and the robot's camera when it finds the target. The
                   two renders come from `python -m trustmap.gazebo_render`
                   (Gazebo needed), which writes them into results/figures/.

These are illustrations, not result rows: every number in them comes from the
same code (generator, episode recipe, observation builder, policies) as the
experiments, but nothing here is averaged or reported as a result.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from trustmap.animate_episode import load_policy  # noqa: E402
from trustmap.episode import BETA_CONCENTRATION, DEFAULT_MAX_DECISIONS, displayed_confidence  # noqa: E402
from trustmap.gazebo_runner import gazebo_episodes  # noqa: E402
from trustmap.generator import CONNECTIVITY, generate_house, object_candidates, place_object  # noqa: E402
from trustmap.observation import FEATURES, VARIANT_KEYS, build_observation, variant_mask  # noqa: E402
from trustmap.metrics import decision_regret  # noqa: E402
from trustmap.optimum import solve_episode  # noqa: E402
from trustmap.planning import astar  # noqa: E402
from trustmap.search import RoomSearch  # noqa: E402

OUT_DIR = Path("results/figures")
DEMO_DIR = Path("results/demo")

# The episode shown in fig_search and fig_observation: the 2D GIF episode (Q23 rule).
HOUSE, EPISODE = 200_000, 16
PPO_CONF_POLICY = "gazebo/policies/ppo_conf.npz"  # the exported median-validation PPO-Conf (9e)
# The Gazebo demo episode shown in fig_gazebo (results/demo/README.md).
GAZEBO_DEMO = "200002_1"

# Same look as report/figures/variable_hierarchy.py: Times-like fonts to match IEEEtran.
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
})
COLUMN_IN, PAGE_IN = 3.5, 7.0  # IEEE two-column widths in inches
CLAIM_COLOR, TARGET_COLOR = "tab:blue", "tab:red"
PATH_COLORS = ("#1b9e77", "#d95f02", "#7570b3")  # decision 1, 2, 3


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"saved {OUT_DIR / name}.pdf/.png")


# ------------------------------------------------------------ house drawing --

def draw_grid(ax, layout, inflation=True):
    """Walls black, the extra area blocked for planning by the robot radius grey."""
    g = layout.grid
    rows, cols = g.shape
    extent = (g.origin[0], g.origin[0] + cols * g.cell_size, g.origin[1], g.origin[1] + rows * g.cell_size)
    blocked = layout.planning_grid.occupied if inflation else g.occupied
    img = np.where(g.occupied, 2, np.where(blocked, 1, 0))
    ax.imshow(img, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=2.2, interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def room_center(layout, k):
    x0, y0, x1, y1 = (v * layout.grid.cell_size for v in layout.rooms[k].rect)
    return (x0 + x1) / 2, (y0 + y1) / 2


def room_label(layout, k):
    t = layout.rooms[k].type
    return "living room" if t == "living" else t


def planned_path(layout, a, b):
    """A* path between two room viewpoints, in meters (the same call as the simulator)."""
    _, path = astar(layout.planning_grid, layout.viewpoints[a], layout.viewpoints[b], CONNECTIVITY)
    return np.array([layout.grid.cell_to_world(c) for c in path])


def play(layout, ep, policy, rng):
    """Play one episode with the room-level rules; return the chosen rooms and the search."""
    search = RoomSearch(layout.house, ep, DEFAULT_MAX_DECISIONS)
    rooms = []
    while not search.done:
        row = policy.choose(search, rng)
        rooms.append(int(ep.row_order[row]))
        search.step(row)
    return rooms, search


def fig_search():
    layout = generate_house(HOUSE)
    ep = gazebo_episodes(HOUSE, EPISODE + 1)[EPISODE]
    rng_seed = [HOUSE, EPISODE]  # the seed animate_episode uses, so this is the GIF episode exactly
    rng = np.random.default_rng(rng_seed)
    target_xy = place_object(layout, ep.object_room, rng)
    D = layout.house.max_distance

    fig, axes = plt.subplots(1, 3, figsize=(PAGE_IN, 2.75))

    # (a) the house as the simulator sees it.
    ax = axes[0]
    draw_grid(ax, layout)
    for k in range(len(layout.rooms)):
        pts = np.array([layout.grid.cell_to_world(c) for c in object_candidates(layout, k)])
        ax.plot(pts[:, 0], pts[:, 1], ".", color="tab:green", markersize=0.6, alpha=0.35, rasterized=True)
    s = ep.start_room
    for k in range(len(layout.rooms)):
        if k == s:
            continue
        pts = planned_path(layout, s, k)
        ax.plot(pts[:, 0], pts[:, 1], "-", color="tab:blue", linewidth=0.8, alpha=0.8)
        x, y = layout.viewpoint_xy(k)
        ax.text(x, y - 0.55, f"{layout.house.distances[s, k]:.1f} m", fontsize=6, color="tab:blue",
                ha="center", va="top", bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    for k in range(len(layout.rooms)):
        x, y = layout.viewpoint_xy(k)
        ax.plot(x, y, "o", color="black", markersize=3.2, zorder=5)
        cx, cy = room_center(layout, k)
        ax.text(cx, cy + 1.0, room_label(layout, k) + (" (start)" if k == s else ""), ha="center", fontsize=6.5,
                bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.8))
    ax.set_title(f"(a) Test house {HOUSE:,}: {layout.width_m:g} m $\\times$ {layout.depth_m:g} m\n"
                 f"$D$ = {D:.1f} m; A* distances from the start", fontsize=7)

    # (b), (c) one episode, two policies.
    optimum = solve_episode(layout.house, ep, DEFAULT_MAX_DECISIONS)
    opt_first = optimum.best_room(ep.start_room, 1 << ep.start_room)
    for ax, spec, letter in ((axes[1], PPO_CONF_POLICY, "b"), (axes[2], "follower", "c")):
        policy = load_policy(spec, "conf")
        rooms, search = play(layout, ep, policy, np.random.default_rng(rng_seed))
        draw_grid(ax, layout, inflation=False)
        for k in rooms:  # searched rooms shaded
            x0, y0, x1, y1 = (v * layout.grid.cell_size for v in layout.rooms[k].rect)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="grey", alpha=0.22, lw=0))
        for k in range(len(layout.rooms)):
            cx, cy = room_center(layout, k)
            if k == ep.claimed_room:
                ax.text(cx, cy + 0.2, f"{room_label(layout, k)}\nmap: here,\n$c$ = {ep.c:.2f}", ha="center",
                        va="center", fontsize=6.5, color=CLAIM_COLOR, fontweight="bold", zorder=2,
                        bbox=dict(fc="white", ec=CLAIM_COLOR, lw=0.6, pad=0.8, alpha=0.9))
            else:
                ax.text(cx, cy + 1.0, room_label(layout, k) + (" (start)" if k == ep.start_room else ""),
                        ha="center", fontsize=6.5)
        here = ep.start_room
        for i, k in enumerate(rooms):
            pts = planned_path(layout, here, k)
            ax.plot(pts[:, 0], pts[:, 1], "-", color=PATH_COLORS[i], linewidth=1.6, zorder=4)
            ax.annotate("", xy=pts[-1], xytext=pts[-4], zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=PATH_COLORS[i], lw=1.2, mutation_scale=7))
            mid = pts[len(pts) // 2]
            ax.text(mid[0], mid[1], str(i + 1), fontsize=6, color="white", ha="center", va="center",
                    fontweight="bold", zorder=5, bbox=dict(boxstyle="circle,pad=0.15", fc=PATH_COLORS[i], ec="none"))
            here = k
        sx, sy = layout.viewpoint_xy(ep.start_room)
        ax.plot(sx, sy, "s", color="black", markersize=4, zorder=6)
        ax.plot(*target_xy, "*", color=TARGET_COLOR, markersize=9, zorder=6)
        order = " $\\rightarrow$ ".join(room_label(layout, k) for k in rooms)
        outcome = "found" if search.success else "not found"
        regret = decision_regret(search, optimum)
        ax.set_title(f"({letter}) {getattr(policy, 'name', spec)}: {order}\n{outcome}, {search.distance_m:.1f} m "
                     f"planned, regret {regret:.1f} m", fontsize=7)
    fig.text(0.5, -0.02, f"Target: {ep.target}, hidden in the {room_label(layout, ep.object_room)} (star); the map "
             f"claims the {room_label(layout, ep.claimed_room)} with $c$ = {ep.c:.2f}, $\\rho$ = 0.4, $\\kappa$ = 1. "
             f"The optimum searches the {room_label(layout, opt_first)} first.", ha="center", fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_search")
    return layout, ep


def fig_observation():
    layout = generate_house(HOUSE)
    ep = gazebo_episodes(HOUSE, EPISODE + 1)[EPISODE]
    searched = np.zeros(len(layout.rooms), dtype=bool)
    searched[ep.start_room] = True
    obs = build_observation(layout.house, ep, ep.start_room, searched)

    names = ("distance $\\tilde d$", "searched", "claimed", "confidence $c$", "habit $h$", "start")
    assert len(names) == len(FEATURES)
    variants = [(v.value, variant_mask(v)) for v in VARIANT_KEYS.values()]
    n_rows, n_cols = obs.shape
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.05))
    # Observation values: shade by value, print the number.
    for i in range(n_rows):
        for j in range(n_cols):
            v = obs[i, j]
            ax.add_patch(Rectangle((j, -i - 1), 1, 1, fc=plt.cm.Blues(0.08 + 0.55 * v), ec="white", lw=1))
            ax.text(j + 0.5, -i - 0.5, f"{v:.2f}" if j in (0, 3, 4) else f"{v:.0f}", ha="center", va="center",
                    fontsize=6.5)
        ax.text(-0.08, -i - 0.5, f"row {i + 1}", ha="right", va="center", fontsize=6.5)
        ax.text(n_cols + 0.08, -i - 0.5, f"({room_label(layout, ep.row_order[i])})", ha="left", va="center",
                fontsize=6, color="0.45", style="italic")
    for j, name in enumerate(names):
        ax.text(j + 0.3, 0.1, name, ha="left", va="bottom", fontsize=6.5, rotation=35, rotation_mode="anchor")
    # Masks: one line per variant, filled = the column is seen, cross = zeroed.
    top = -n_rows - 0.35
    for v, (vname, mask) in enumerate(variants):
        y = top - v * 0.62
        ax.text(-0.08, y - 0.27, vname, ha="right", va="center", fontsize=6.5)
        for j in range(n_cols):
            seen = mask[j] > 0
            ax.add_patch(Rectangle((j + 0.3, y - 0.5), 0.4, 0.45, fc="0.25" if seen else "white", ec="0.25",
                                   lw=0.6))
            if not seen:
                ax.plot([j + 0.3, j + 0.7], [y - 0.5, y - 0.05], color="tab:red", lw=0.8)
    ax.text(n_cols + 0.08, top - 0.9, "filled: seen\ncrossed: set to 0", ha="left", va="center", fontsize=6,
            color="0.35")
    ax.set_xlim(-1.3, n_cols + 1.6)
    ax.set_ylim(top - len(variants) * 0.62 - 0.05, 2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig_observation")


def beta_pdf(x, a, b):
    """Density of the Beta(a, b) distribution (written out, so no SciPy is needed)."""
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(log_norm + (a - 1) * np.log(x) + (b - 1) * np.log(1 - x))


def fig_map():
    rhos = (0.2, 0.4, 0.6, 0.8)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(rhos)))
    r = np.linspace(0.001, 0.999, 500)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.55))
    for rho, col in zip(rhos, colors):
        a.plot(r, beta_pdf(r, BETA_CONCENTRATION * (1 - rho), BETA_CONCENTRATION * rho), color=col, lw=1.1,
               label=f"$\\rho$ = {rho}")
    a.set_xlabel("true reliability $r$")
    a.set_ylabel("density")
    a.set_title("(a) $r\\sim$ Beta$(10(1-\\rho),10\\rho)$")
    a.legend(frameon=False, handlelength=1.2, loc="upper center", ncol=2, columnspacing=0.8)
    a.set_ylim(0, 5.4)
    a.set_yticks([0, 2, 4])
    for kappa, style, label in ((0.5, ":", "$\\kappa$ = 0.5"), (1.0, "-", "$\\kappa$ = 1"),
                                (3.0, "--", "$\\kappa$ = 3")):
        b.plot(r, [displayed_confidence(x, kappa) for x in r], style, color="black", lw=1.0, label=label)
    b.set_xlabel("true reliability $r$")
    b.set_ylabel("displayed confidence $c$")
    b.set_title("(b) $c=\\sigma(\\kappa\\,$logit$\\,r)$")
    b.legend(frameon=False, handlelength=1.4, loc="upper left", fontsize=5.5, borderaxespad=0.1)
    b.set_aspect("equal")
    for ax in (a, b):
        ax.set_xlim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    b.set_ylim(0, 1)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_map")


def video_frames(path, fps):
    """All frames of an MP4 at `fps`, as an (n, h, w, 3) uint8 array (read through ffmpeg)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True)
    w, h = (int(v) for v in probe.stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"fps={fps}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def driven_trail(frames):
    """Pixels of the overhead view the robot covered in any frame, and in the last frame.

    The robot is the only blue-violet object in the overhead view (R and G well below B).
    """
    view = frames[:, OVERHEAD[0]:OVERHEAD[1], OVERHEAD[2]:OVERHEAD[3]].astype(int)
    robot = (view[..., 2] > 170) & (view[..., 2] - view[..., 0] > 70) & (view[..., 2] - view[..., 1] > 50)
    return robot.any(axis=0), robot[-1]


OVERHEAD = (32, 688, 80, 640)  # rows and columns of the house inside the 1280 x 720 demo video


def fig_demo():
    """The last frame of the demo video (overhead view and decision panel) with the driven trail added."""
    folder = DEMO_DIR / GAZEBO_DEMO
    frames = video_frames(folder / "video.mp4", fps=4)
    trail, last = driven_trail(frames)
    img = frames[-1].astype(int).copy()
    view = img[OVERHEAD[0]:OVERHEAD[1], OVERHEAD[2]:OVERHEAD[3]]
    view[trail & ~last] = (0.45 * view[trail & ~last] + 0.55 * np.array([60, 80, 200])).astype(int)
    fig, ax = plt.subplots(figsize=(PAGE_IN, PAGE_IN * img.shape[0] / img.shape[1]))
    ax.imshow(img.astype(np.uint8))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig_demo")


def fig_gazebo():
    """Rendered house (trustmap.gazebo_render), labelled robot close-up, and the robot's camera at detection."""
    folder = DEMO_DIR / GAZEBO_DEMO
    meta = json.loads((folder / "episode.json").read_text())
    scene = plt.imread(OUT_DIR / "gazebo_scene.png")
    robot = plt.imread(OUT_DIR / "gazebo_robot.png")
    points = json.loads((OUT_DIR / "gazebo_robot_points.json").read_text())
    still = plt.imread(folder / "still.png")

    fig, axes = plt.subplots(1, 3, figsize=(PAGE_IN, 1.95))
    a, b, c = axes
    a.imshow(scene[60:1150, 0:1600])
    a.set_title(f"(a) Test house {meta['house']:,} in Gazebo", fontsize=7)
    b.imshow(robot[60:880, 150:1100])
    b.set_title("(b) The robot (radius 0.20 m)", fontsize=7)
    labels = {"lidar": ("360° lidar", (0, -70)), "camera": ("front camera", (-10, -70)),
              "wheel": ("drive wheel", (110, 60))}
    for name, (text, (dx, dy)) in labels.items():
        u, v = points[name]
        u, v = u - 150, v - 60  # the same crop as the image
        b.plot(u, v, "o", ms=3.5, mfc="white", mec="black", mew=0.8)
        b.annotate(text, (u, v), xytext=(u + dx, v + dy), fontsize=6.5, ha="center",
                   arrowprops=dict(arrowstyle="-", lw=0.6, color="black"),
                   bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    c.imshow(still)
    c.set_title(f"(c) Robot camera: {meta['shown_to_robot']['target']} found", fontsize=7)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_gazebo")


FIGURES = {"search": fig_search, "observation": fig_observation, "map": fig_map, "demo": fig_demo,
           "gazebo": fig_gazebo}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", nargs="*", help=f"any of {', '.join(FIGURES)} (default: all)")
    a = p.parse_args()
    unknown = set(a.which) - set(FIGURES)
    if unknown:
        p.error(f"unknown figure(s): {', '.join(sorted(unknown))}")
    for name in a.which or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()

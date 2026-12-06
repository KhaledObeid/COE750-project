"""Figure: how the episode variables depend on each other (report, Methodology).

    python variable_hierarchy.py OUTDIR

Writes OUTDIR/variable_hierarchy.pdf (vector, for LaTeX) and .png (preview).
Sized for a two-column IEEE figure* (7.0 x 2.6 in), Times-like STIX fonts.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

W, H = 7.0, 2.62
TITLE, BODY = 8.0, 6.8
EDGE = "#222222"
STYLE = {
    "set":    dict(fc="#ffffff", ec=EDGE, ls="-"),     # set by the experimenter (config)
    "hidden": dict(fc="#e4e4e4", ec=EDGE, ls="--"),    # drawn per episode, hidden from the policy
    "seen":   dict(fc="#d6e6f5", ec=EDGE, ls="-"),     # observed by the policy
}

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

boxes = {}


def box(key, cx, cy, w, h, kind, title, body):
    s = STYLE[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.05",
                                fc=s["fc"], ec=s["ec"], ls=s["ls"], lw=0.7, zorder=2))
    ax.text(cx, cy + h / 2 - 0.13, title, ha="center", va="center", fontsize=TITLE,
            fontweight="bold", zorder=3)
    ax.text(cx, cy - 0.07, body, ha="center", va="center", fontsize=BODY,
            linespacing=1.15, zorder=3)
    boxes[key] = (cx, cy, w, h)


def edge(key, side, frac=0.5):
    """Point on a box side; frac runs 0..1 along the side (bottom-to-top or left-to-right)."""
    cx, cy, w, h = boxes[key]
    if side == "l":
        return cx - w / 2, cy - h / 2 + frac * h
    if side == "r":
        return cx + w / 2, cy - h / 2 + frac * h
    if side == "t":
        return cx - w / 2 + frac * w, cy + h / 2
    return cx - w / 2 + frac * w, cy - h / 2


def arrow(points):
    """Polyline through points, arrowhead on the last segment."""
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=EDGE, lw=0.7, zorder=1, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=7,
                                 color=EDGE, lw=0.7, shrinkA=0, shrinkB=0, zorder=1))


# Column 1: dials set in the configuration
bw, bh = 1.5, 0.52
c1, c2, c3, c4 = 0.85, 2.6, 4.35, 6.12
y = [2.31, 1.68, 1.05, 0.42]
box("kappa", c1, y[0], bw, bh, "set", r"Calibration $\kappa$",
    "Distorts $c$ away from $r$;\n$\\kappa=1$ is calibrated.")
box("rho", c1, y[1], bw, bh, "set", r"Corruption $\rho$",
    "Sets how often the map is\nwrong; mean of $r$ is $1-\\rho$.")
box("lam", c1, y[2], bw, bh, "set", r"Claim mixture $\lambda$",
    "Chance the claim is a uniform\nroom instead of a habit room.")
box("w", c1, y[3], bw, bh, "set", r"Habit table $w_o(\tau)$",
    "How usual target $o$ is in\neach room type $\\tau$.")

# Column 2: drawn first
box("r", c2, y[1], bw, bh, "hidden", r"True reliability $r$",
    "$r\\sim\\mathrm{Beta}(10(1-\\rho),10\\rho)$,\ndrawn per episode.")
box("m", c2, 0.735, bw, bh, "seen", r"Claimed room $m$",
    "Uniform with probability $\\lambda$,\notherwise drawn from $w_o$.")

# Column 3: derived from column 2
box("c", c3, y[0], bw, bh, "seen", r"Confidence $c$",
    "$c=\\sigma(\\kappa\\,\\mathrm{logit}\\,r)$, the only\nreliability the policy sees.")
box("s", c3, 0.735, bw, bh, "seen", r"Start room $s$",
    "Uniform over the four\nrooms other than $m$.")

# Column 4: outcome
box("obj", c4, 1.2, 1.55, 0.9, "hidden", "Object room",
    "In $m$ with probability $r$;\notherwise in one of the\nthree other non-start\nrooms, in proportion\nto $w_o$.")

# Arrows
arrow([edge("kappa", "r"), edge("c", "l")])                                   # kappa -> c
arrow([edge("rho", "r"), edge("r", "l")])                                     # rho -> r
xr, yr = edge("r", "r", 0.8)
xc, yc = edge("c", "l", 0.25)
arrow([(xr, yr), (xr + 0.14, yr), (xr + 0.14, yc), (xc, yc)])                 # r -> c
arrow([edge("r", "r", 0.3), (edge("obj", "l", 0.85)[0], edge("r", "r", 0.3)[1])])  # r -> object
xl, yl = edge("lam", "r")
xm, ym = edge("m", "l", 0.75)
arrow([(xl, yl), (xl + 0.12, yl), (xl + 0.12, ym), (xm, ym)])                 # lambda -> m
xw, yw = edge("w", "r", 0.6)
xm2, ym2 = edge("m", "l", 0.25)
arrow([(xw, yw), (xw + 0.12, yw), (xw + 0.12, ym2), (xm2, ym2)])              # w -> m
arrow([edge("m", "r"), edge("s", "l")])                                       # m -> s
xs_, ys_ = edge("s", "r")
xo, _ = edge("obj", "l")
arrow([(xs_, ys_), (xs_ + 0.12, ys_), (xs_ + 0.12, 0.93), (xo, 0.93)])        # s -> object
xm3, ym3 = edge("m", "t", 0.8)
arrow([(xm3, ym3), (xm3, 1.2), (xo, 1.2)])                                    # m -> object
xw2, yw2 = edge("w", "b", 0.5)
xob, yob = edge("obj", "b", 0.5)
arrow([(xw2, yw2), (xw2, 0.07), (xob, 0.07), (xob, yob)])                     # w -> object

# Legend (top right)
lx, ly = 5.45, 2.47
for i, (kind, label) in enumerate([("set", "set by the experimenter"),
                                   ("hidden", "hidden from the policy"),
                                   ("seen", "observed by the policy")]):
    s = STYLE[kind]
    yy = ly - i * 0.17
    ax.add_patch(FancyBboxPatch((lx, yy - 0.05), 0.16, 0.1, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=s["fc"], ec=s["ec"], ls=s["ls"], lw=0.6))
    ax.text(lx + 0.22, yy, label, ha="left", va="center", fontsize=BODY)

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "variable_hierarchy.pdf")
fig.savefig(out / "variable_hierarchy.png", dpi=300)
print("written", out / "variable_hierarchy.pdf")

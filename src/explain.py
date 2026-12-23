"""How the testbed is wired, and why a drone cannot tilt like a lander.  Writes ../figures/concept.png."""

import sys
from matplotlib.patches import FancyBboxPatch
from plotstyle import *
from testbed import *
from animate import draw_drone, draw_lander

F = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
)
fig = plt.figure(figsize=(7.2, 4.5))
g = fig.add_gridspec(2, 3, height_ratios=(1, 1.15))
ax = fig.add_subplot(g[0, :])
noaxis(ax)
ax.set(xlim=(0, 100), ylim=(0, 30), title="The landing software only ever sees the drone")


def box(x, w, t, c="#EDF1F6", e="#444", y=12, h=11):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1", fc=c, ec=e, lw=0.9)
    )
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)


def arr(p, q, t=None):
    ax.annotate(
        "", q, p, arrowprops=dict(arrowstyle="-|>", lw=1, color="#444", shrinkA=0, shrinkB=0)
    )
    t and ax.text((p[0] + q[0]) / 2, p[1] + 1, t, ha="center", fontsize=7.5)


box(1, 17, "landing software\nguidance, hazards", "#DCE8F4", C["blue"])
box(28, 17, "lander model\nlunar gravity, lags")
box(55, 17, "drone controller\nfeedback, observer")
box(82, 17, "drone\nEarth gravity, wind")
arr((18.5, 17.5), (27.6, 17.5), "thrust")
arr((45.5, 17.5), (54.6, 17.5), "motion")
arr((72.5, 17.5), (81.6, 17.5), "rotors")
ax.plot([90.5, 90.5, 9.5], [11.7, 5, 5], color="#444", lw=1)
arr((9.5, 5), (9.5, 11.6))
ax.text(50, 6, "position, velocity and lidar data of the drone", ha="center", fontsize=7.5)
a_ = 0.6  # m/s2 sideways while hovering
for j, (t, gr) in enumerate((("Lander on the Moon", GM), ("Drone on Earth", GE))):
    a = fig.add_subplot(g[1, j])
    th = np.arctan2(a_, gr)
    a.set(
        xlim=(-1.6, 1.9), ylim=(-1.6, 1.9), aspect="equal", title=f"{t}: {np.degrees(th):.2g} deg"
    )
    noaxis(a)
    (draw_lander(a, 1.0)(0, 0, th, 1.6) if j == 0 else draw_drone(a, 1.1, C["blue"])(0, 0, th))
    k = 1.15 / gr
    o = np.array([0, 0.5 if j == 0 else 0.15])
    for v, c, l in (
        ((a_ * k, gr * k), C["orange"], "thrust"),
        ((0, -gr * k), "k", "gravity"),
        ((a_ / 0.6 * 0.9, 0), C["green"], "0.6 m/s$^2$"),
    ):
        a.annotate("", o + v, o, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8), zorder=9)
        q = o + np.array(v) * 1.06
        a.text(
            q[0] + (0.06 if l != "gravity" else 0.08),
            q[1],
            l,
            color=c,
            fontsize=8,
            ha="left",
            va="center" if l != "thrust" else "bottom",
            zorder=9,
        )
    letter(a, "bc"[j])
letter(ax, "a")
a = fig.add_subplot(g[1, 2])
s = np.linspace(0, 1.4, 50)
for gr, c, ls, l in (
    (GM, C["orange"], "--", "lander on the Moon"),
    (GE, C["blue"], "-", "drone on Earth"),
):
    a.plot(s, np.degrees(np.arctan2(s, gr)), color=c, ls=ls, label=l)
a.set(
    xlabel="sideways acceleration [m/s$^2$]",
    ylabel="tilt [deg]",
    title="The gimbal adds the difference",
    ylim=(0, 48),
)
a.legend(fontsize=7.5, loc="upper left")
letter(a, "d")
fig.savefig(f"{F}/concept.png")
print("tilt", np.degrees(np.arctan2(a_, [GM, GE])).round(1))

"""One landing in 12 m/s wind: the drone and the lander it has to imitate.  Writes ../figures/landing.gif."""

import sys
from plotstyle import *
from testbed import *
from run import make

F = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
)
NR, WIND = 12, 12.0
RUNS = {"pd": ("Feedback only", C["orange"]), "ff+dob": ("With disturbance observer", C["blue"])}


def draw_drone(ax, k, col):
    body = ax.plot([], [], color=col, lw=3.5, solid_capstyle="round", zorder=6)[0]
    rot = ax.plot([], [], color="k", lw=1.6, zorder=7)[0]

    def put(x, z, th):
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        q = lambda P: (k * np.array(P) @ R.T + [x, z]).T
        body.set_data(*q([[-0.5, 0], [0.5, 0]]))
        rot.set_data(
            *q(
                [
                    [-0.72, 0.13],
                    [-0.28, 0.13],
                    [np.nan] * 2,
                    [-0.5, 0],
                    [-0.5, 0.13],
                    [np.nan] * 2,
                    [0.28, 0.13],
                    [0.72, 0.13],
                    [np.nan] * 2,
                    [0.5, 0],
                    [0.5, 0.13],
                ]
            )
        )

    return put


def draw_lander(ax, k):
    h = ax.fill([0], [0], fc="#D5D9DF", ec="#8A8F98", lw=1, zorder=3)[0]
    g = ax.plot([], [], color="#8A8F98", lw=1.3, zorder=3)[0]
    f = ax.fill([0], [0], fc="#F2B233", ec="none", alpha=0.7, zorder=2)[0]

    def put(x, z, th, a):
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        q = lambda P: k * np.array(P) @ R.T + [x, z]
        h.set_xy(
            q([[-0.6, -0.1], [-0.35, 0.45], [0.35, 0.45], [0.6, -0.1], [0.35, -0.4], [-0.35, -0.4]])
        )
        g.set_data(*q([[-0.5, -0.1], [-0.95, -0.85], [np.nan] * 2, [0.5, -0.1], [0.95, -0.85]]).T)
        f.set_xy(q([[-0.2, -0.4], [0.2, -0.4], [0, -0.4 - 0.5 * a]]))

    return put


if __name__ == "__main__":
    T = [make(s) for s in range(NR)]
    G = {m: fly(NR, 11, T, wind=WIND, mode=m, log=True) for m in RUNS}
    L = {m: g["log"] for m, g in G.items()}
    dist = {m: np.linalg.norm(q[:, :, :3] - q[:, :, 16:19], axis=2) for m, q in L.items()}
    end = lambda m, i: next(
        (
            k
            for k in range(len(L[m]))
            if L[m][k, i, 2] - T[i].sample(T[i].z, *L[m][k, i, :2]) < 0.02
        ),
        len(L[m]) - 1,
    )
    k = next(
        i
        for i in range(NR)
        if all(G[m]["diverted"][i] for m in RUNS)
        and np.hypot(*(G["pd"]["sites"][i] - G["ff+dob"]["sites"][i])) < 1
    )
    n = max(end(m, k) for m in RUNS)
    print(
        "landing",
        k,
        {
            m: (
                end(m, k) * 0.05,
                "RMS cm",
                round(100 * float(np.sqrt((dist[m][: end(m, k), k] ** 2).mean())), 1),
                "largest",
                round(100 * float(dist[m][: end(m, k), k].max()), 1),
            )
            for m in RUNS
        },
    )
    ter, m0 = T[k], "ff+dob"
    d = (L["pd"][20 : end("pd", k), k, :2] - L["pd"][20 : end("pd", k), k, 16:18]).mean(0)
    u = d / np.linalg.norm(
        d
    )  # the close-ups look across the direction in which the wind pushes the drone
    fig = plt.figure(figsize=(8.0, 5.0), dpi=100)
    g = fig.add_gridspec(2, 3, height_ratios=(1.7, 1), width_ratios=(1, 1, 1))
    A = fig.add_subplot(g[0, 0])
    x = np.linspace(-30, 14, 300)
    A.fill_between(x, ter.sample(ter.z, x, x * 0 + G[m0]["tgt"][k, 1]), -4, color=C["light"], lw=0)
    A.set(
        xlim=(-30, 14),
        ylim=(-3, 49),
        xlabel="along track [m]",
        ylabel="height [m]",
        title="Descent, new site at 28 m",
    )
    path = A.plot([], [], color=C["blue"], lw=1.4)[0]
    mk = A.plot([], [], "o", color="w", mec=C["blue"], mew=1.8, ms=7)[0]
    tg = A.plot([0], [ter.sample(ter.z, 0.0, 0.0)], "v", color=C["red"], ms=7)[0]
    Z, DR, LA = {}, {}, {}
    for j, (m, (l, c)) in enumerate(RUNS.items()):
        a = fig.add_subplot(g[0, 1 + j])
        a.set(xlim=(-1.5, 1.5), ylim=(-1.75, 1.75), aspect="equal", title=l)
        a.title.set_color(c)
        noaxis(a)
        a.axhline(0, color="#EEE", lw=0.8, zorder=0)
        a.axvline(0, color="#EEE", lw=0.8, zorder=0)
        a.plot([0.95, 1.45], [-1.6, -1.6], color="k", lw=1.5)
        a.text(1.2, -1.55, "50 cm", ha="center", va="bottom", fontsize=7.5)
        Z[m], LA[m], DR[m] = (
            a.text(-1.45, 1.7, "", va="top", fontsize=8.5, linespacing=1.4),
            draw_lander(a, 0.9),
            draw_drone(a, 0.9, c),
        )
    B = fig.add_subplot(g[1, :])
    ln = {
        m: B.plot([], [], color=c, ls=s, label=l)[0]
        for (m, (l, c)), s in zip(RUNS.items(), ("--", "-"))
    }
    B.set(
        xlim=(0, n * 0.05),
        ylim=(0, 60),
        xlabel="time [s]",
        title="Distance between drone and lander model [cm]",
    )
    B.legend(loc="upper right")
    fig.text(
        0.36,
        0.415,
        "Grey: lander model, kept at the centre.  Colour: drone.  Wind from the left",
        fontsize=8,
    )

    def draw(i):
        i *= 4
        for m in RUNS:
            q = L[m][min(i, end(m, k)), k]
            tl, td = q[12:14] @ u, q[14:16] @ u
            LA[m](0, 0, tl, np.linalg.norm(q[6:9] + [0, 0, GM]))
            DR[m]((q[:2] - q[16:18]) @ u, q[2] - q[18], td)
            Z[m].set_text(
                f"off by {100 * dist[m][min(i, end(m, k)), k]:.0f} cm\ntilt: drone {np.degrees(td):+.0f}, lander {np.degrees(tl):+.0f} deg"
            )
            e = min(i, end(m, k)) + 1
            ln[m].set_data(np.arange(e) * 0.05, 100 * dist[m][:e, k])
        q = L[m0][: min(i, end(m0, k)) + 1, k]
        path.set_data(q[:, 0], q[:, 2])
        mk.set_data([q[-1, 0]], [q[-1, 2]])
        if q[-1, 2] - q[0, 2] < -17.5:
            tg.set_data([G[m0]["tgt"][k, 0]], [G[m0]["tgt"][k, 2]])

    movie(f"{F}/landing.gif", fig, draw, n // 4 + 1, fps=12, colors=80)

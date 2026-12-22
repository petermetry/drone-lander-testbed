import json, pickle, os
from plotstyle import *
from testbed import *
from run import make, OUT, WINDS, MODES, here

F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
ref, dr = pickle.load(open(f"{OUT}/traces.pkl", "rb"))
run = R["runs"]
nm = {"pd": "feedback only", "ff": "+ lander acceleration", "ff+dob": "+ disturbance observer"}
col = dict(zip(MODES, (C["grey"], C["orange"], C["blue"])))
k = next(
    i
    for i in range(12)
    if dr["diverted"][i]
    and ref["diverted"][i]
    and np.hypot(*(dr["sites"][i] - ref["sites"][i])) < 1
)
T = make(k)
A, B = ref["log"][:, k], dr["log"][:, k]
t = np.arange(len(B)) * 0.05
end = lambda G: next(
    (i for i in range(len(G)) if G[i, 2] - T.sample(T.z, G[i, 0], G[i, 1]) < 0.02), len(G)
)
na, nb = end(A), end(B)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), width_ratios=(1, 1.15, 1))
X, Y, cost, p = dr["scans"][k]
ax[0].plot(A[:na, 0], A[:na, 2], color="k", lw=3, alpha=0.25)
ax[0].plot(B[:nb, 0], B[:nb, 2], color=C["blue"], lw=1.3)
g = np.linspace(-26, 20, 300)
ax[0].fill_between(g, T.sample(T.z, g, g * 0 + dr["tgt"][k, 1]), -3, color=C["light"])
ax[0].plot(*p[[0, 2]], "o", color=C["red"])
ax[0].annotate(
    "scan, divert", p[[0, 2]], xytext=(12, 0), textcoords="offset points", fontsize=8, va="center"
)
ax[0].text(-9, 38, "grey: lander model\nblue: drone, 6 m/s wind", fontsize=8)
ax[0].set(
    xlabel="along track [m]",
    ylabel="height [m]",
    title="Same descent, flown twice",
    ylim=(-3, 48),
    xlim=(-28, 20),
)
im = ax[1].imshow(
    np.clip(cost, 0, 2),
    extent=(X.min(), X.max(), Y.min(), Y.max()),
    origin="lower",
    cmap="cividis",
    vmin=0,
    vmax=2,
)
ax[1].plot(0, 0, "x", color="w", ms=8, mew=2)
ax[1].plot(*dr["tgt"][k, :2], "o", mfc="none", mec="w", ms=9, mew=2)
ax[1].set(xlabel="x [m]", ylabel="y [m]", title="Hazard cost, drone scan")
plt.colorbar(im, ax=ax[1], label="unsafe above 1", shrink=0.6, ticks=[0, 1, 2])
ax[2].plot(t[:nb], np.degrees(B[:nb, 12]), color="k", lw=3, alpha=0.25)
ax[2].plot(t[:nb], np.degrees(B[:nb, 14]), color=C["blue"])
ax[2].text(5, 12.5, "grey: lander tilt\nblue: drone tilt", fontsize=8)
ax[2].set(
    xlabel="time [s]", ylabel="pitch-plane tilt [deg]", title="Tilt does not match", ylim=(-20, 18)
)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/example.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8))
for i, m in enumerate(MODES):
    s = [run[f"{m}|{w:g}"] for w in WINDS]
    ax[0].plot(
        WINDS, [100 * q["pos_err"][0] for q in s], marker=MK[i], ls=LS[i], color=col[m], label=nm[m]
    )
    ax[1].plot(WINDS, [100 * q["miss"][1] for q in s], marker=MK[i], ls=LS[i], color=col[m])
    if m != "ff":
        b = R["bandwidth"][m]
        ax[2].plot(b["freq"], 20 * np.log10(b["x"]["gain"]), marker=MK[i], ls=LS[i], color=col[m])
ax[1].axhline(100 * run["lander model"]["miss"][1], color="k", lw=0.8, ls=":")
ax[1].text(
    12,
    100 * run["lander model"]["miss"][1] - 0.4,
    "lander model alone",
    ha="right",
    va="top",
    fontsize=8,
)
ax[0].set(
    xlabel="mean wind [m/s]", ylabel="RMS distance [cm]", title="Drone to lander model", ylim=0
)
ax[1].set(xlabel="mean wind [m/s]", ylabel="95th percentile [cm]", title="Touchdown miss", ylim=0)
ax[2].axhline(-3, color=C["light"], lw=0.8)
ax[2].axvspan(0.05, 1 / (2 * np.pi * 0.5), color=C["green"], alpha=0.12, lw=0)
ax[2].text(0.09, -19, "lander attitude\nbandwidth", fontsize=8, color=C["green"])
ax[2].set(
    xscale="log",
    xlabel="frequency [Hz]",
    ylabel="gain [dB]",
    title="Lateral accel., drone / lander",
    ylim=(-26, 6),
    xlim=(0.08, 5),
    xticks=[0.1, 0.3, 1, 3],
    xticklabels=["0.1", "0.3", "1", "3"],
)
ax[2].minorticks_off()
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/fidelity.png")
